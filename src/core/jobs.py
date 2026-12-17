"""Bounded durable job queue. No HTTP, desktop or model-specific imports."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import secrets
import time
import uuid
from .configuration import read_json, save_json
from .generation_checkpoint import checkpoint_directory, read_checkpoint_summary, validate_resume
from .resource_policy import ResourcePolicy

TERMINAL = frozenset({'completed', 'failed', 'cancelled'})


class QueueFullError(ValueError):
    """Admission limit reached; callers may map this to HTTP 429."""
    code = 'queue_full'


class JobService:
    def __init__(self, config, registry, executor, resource_policy=None, *,
                 max_workers=1, max_queue=20, worker_devices=None, recover_queued=False,
                 elastic_max_devices=1, parallel_min_tokens=1024):
        if type(max_workers) is not int or not 1 <= max_workers <= 32:
            raise ValueError('max_workers must be an integer in 1..32')
        if type(max_queue) is not int or not 0 <= max_queue <= 10000:
            raise ValueError('max_queue must be an integer in 0..10000')
        if type(recover_queued) is not bool:
            raise ValueError('recover_queued must be boolean')
        if worker_devices is not None and (not isinstance(worker_devices,(list,tuple)) or
                len(worker_devices) != max_workers or any(device is not None and
                (type(device) is not int or device < 0) for device in worker_devices)):
            raise ValueError('worker_devices must contain one non-negative CUDA index or null per worker')
        if type(elastic_max_devices) is not int or elastic_max_devices not in (1,2,4,8):
            raise ValueError('elastic_max_devices must be 1, 2, 4 or 8')
        if type(parallel_min_tokens) is not int or not 1 <= parallel_min_tokens <= 1000000:
            raise ValueError('Invalid parallel attention threshold')
        if elastic_max_devices > 1 and (worker_devices is None or None in worker_devices or
                                       len(set(worker_devices)) != len(worker_devices)):
            raise ValueError('Elastic attention requires unique explicit worker GPU indices')
        self.config, self.registry, self.executor = config, registry, executor
        self.max_workers, self.max_queue = max_workers, max_queue
        self.worker_devices = tuple(worker_devices) if worker_devices is not None else (None,)*max_workers
        self.recover_queued = recover_queued
        self.elastic_max_devices, self.parallel_min_tokens = elastic_max_devices, parallel_min_tokens
        self.folder = config.data_dir / 'jobs'
        self.folder.mkdir(parents=True, exist_ok=True)
        self._jobs, self._payloads = {}, {}
        self._queue = asyncio.Queue()
        self._runner = self._active = None
        self._active_id = None
        self._runners, self._active_tasks, self._slot_jobs = [], {}, {}
        self._borrowed_slots, self._device_groups = {}, {}
        self._slot_changed = asyncio.Event()
        self._waiting, self._sequence = {}, 0
        self._closing = False
        self.resource_policy = resource_policy or ResourcePolicy(config.data_dir, config.resources)

    @property
    def active_job(self):
        return next(iter(self.active_jobs), None)

    @property
    def active_jobs(self):
        return [ident for slot,(ident,attempt) in sorted(self._slot_jobs.items())
            if self._jobs[ident]['status']=='running' and self._jobs[ident].get('attempts',1)==attempt]

    def _enqueue(self, job):
        self._sequence += 1
        attempt = job.get('attempts',1)
        self._waiting[job['id']] = (attempt,self._sequence)
        self._queue.put_nowait((job['id'],attempt))
        self._slot_changed.set()

    def _waiting_ids(self):
        return [ident for ident,(attempt,sequence) in sorted(self._waiting.items(),key=lambda item:item[1][1])
            if self._jobs[ident]['status']=='queued' and self._jobs[ident].get('attempts',1)==attempt]

    def _check_capacity(self):
        if (sum(job['status'] not in TERMINAL for job in self._jobs.values()) +
                len(self._borrowed_slots)) >= self.max_workers+self.max_queue:
            raise QueueFullError('Очередь заполнена. Дождитесь завершения задач.')

    def _refresh_compatibility(self):
        current = next(iter(sorted(self._slot_jobs.items())),None)
        self._active_id = current[1][0] if current else None
        self._active = self._active_tasks.get(current[1]) if current else None

    def queue_status(self):
        running = self.active_jobs
        workers = []
        for slot in range(self.max_workers):
            ident = (self._slot_jobs.get(slot) or self._borrowed_slots.get(slot) or (None,None))[0]
            workers.append({'id':slot+1,'job_id':ident,'device':self.worker_devices[slot],
                'role':'attention' if slot in self._borrowed_slots else 'inference',
                'pid':self._jobs[ident].get('worker_pid') if ident else None})
        status = {'max_workers':self.max_workers,'max_queue':self.max_queue,
            'running':len(running),'queued':len(self._waiting_ids()),
            'available_workers':self.max_workers-len(self._slot_jobs)-len(self._borrowed_slots),'workers':workers,
            'elastic_max_devices':self.elastic_max_devices,
            'recover_queued':self.recover_queued,'stopping':self._closing}
        executor_status = getattr(self.executor, 'status', None)
        if callable(executor_status): status['executor'] = executor_status()
        return status

    @property
    def has_pending(self):
        return any(job['status'] in ('queued','running') for job in self._jobs.values())

    async def start(self):
        if self._runner is not None or self._closing:
            raise RuntimeError('Job service was already started or closed')
        for path in self.folder.glob('*/status.json'):
            job = read_json(path)
            if not job or job.get('id') != path.parent.name: continue
            self._jobs[job['id']] = job
        for job in sorted(self._jobs.values(),key=lambda item:(item.get('created',0),item['id'])):
            if job.get('status')=='queued' and self.recover_queued:
                try:
                    payload = self._read_payload(job)
                    if payload.get('resume'):
                        self._validate_resume_placement(payload)
                    state = self._validate_payload(payload,checkpoint=checkpoint_directory(Path(payload['output'])).exists())
                    if state.get('fingerprint') != job.get('fingerprint'):
                        raise ValueError('Backend changed while the job was queued')
                    self._payloads[job['id']] = payload
                    self._update(job,stage='В очереди после перезапуска',error=None,cancel_requested=False)
                    self._enqueue(job)
                    continue
                except (ValueError,KeyError,TypeError,OSError) as exc:
                    self._update(job,status='failed',stage='Не удалось восстановить очередь',progress=None,
                        cancel_requested=False,error=str(exc))
                    continue
            if job.get('status') not in TERMINAL:
                self._update(job, status='failed', stage='Задача прервана',
                    progress=None, cancel_requested=False,
                    error='Движок был остановлен. Продолжите задачу из истории.')
        self._runners = [asyncio.create_task(self._consume(slot)) for slot in range(self.max_workers)]
        self._runner = asyncio.create_task(self._wait_workers())

    async def _wait_workers(self):
        await asyncio.gather(*self._runners)

    async def close(self):
        self._closing = True
        self._slot_changed.set()
        for slot,runner in enumerate(self._runners):
            active = self._active_tasks.get(self._slot_jobs.get(slot))
            # A repeated cancellation must not interrupt executor subprocess cleanup.
            if not active or not active.cancelling():
                runner.cancel()
        if self._runners:
            await asyncio.gather(*self._runners,return_exceptions=True)
        if self._runner:
            await asyncio.gather(self._runner,return_exceptions=True)
        for job in self._jobs.values():
            if job['status'] not in TERMINAL:
                if self.recover_queued and job['status']=='queued':
                    self._update(job,stage='В очереди · движок остановлен')
                    continue
                self._update(job, status='cancelled', stage='Движок остановлен')
        self._refresh_compatibility()
        closer = getattr(self.executor, 'close', None)
        if callable(closer):
            import inspect
            result = closer()
            if inspect.isawaitable(result): await result

    def backends(self):
        result = []
        setup = read_json(self.config.data_dir/'model-setup'/'status.json') or {}
        for ident, backend in self.config.backends.items():
            plugin = self.registry.get(backend['provider'])
            state = plugin.status(backend['config'])
            completed = any(j['status'] == 'completed' and j.get('backend') == ident and
                j.get('fingerprint') == state.get('fingerprint') for j in self._jobs.values())
            result.append({'id': ident, 'provider': backend['provider'], **plugin.describe(), **state,
                'runtime_ready': self.config.python.is_file(),
                'ready': bool(state.get('available') and self.config.python.is_file()),
                'setup': setup if ident==self.config.default_backend and setup.get('provider')==backend['provider'] else None,
                'successful_run': completed, 'default': ident == self.config.default_backend})
        return result

    def submit(self, spec, resolved_inputs, *, provenance=None):
        # No await from validation through put_nowait: enqueue and state are atomic on this event loop.
        if self._closing: raise ValueError('Engine is stopping')
        spec = deepcopy(spec)
        if provenance is not None:
            from world.validation import finite_json
            provenance = finite_json(provenance,max_bytes=16*1024)
            if not isinstance(provenance,dict): raise ValueError('Provenance must be an object')
        backend_id = spec.get('backend') or self.config.default_backend
        if backend_id not in self.config.backends: raise ValueError('Unknown backend')
        backend = deepcopy(self.config.backends[backend_id])
        plugin = self.registry.get(backend['provider'])
        from .resolution import normalize
        spec = normalize(spec, plugin.describe(), inputs=resolved_inputs)
        spec['backend'] = backend_id
        spec['seed'] = spec['seed'] if spec['seed'] >= 0 else secrets.randbelow(2**53)
        plugin.validate(spec, backend['config'])
        state = plugin.status(backend['config'])
        if not state.get('available'): raise ValueError(state.get('unavailable_reason', 'Backend is unavailable'))
        if not self.config.python.is_file(): raise ValueError('Не найден Python для вычислительной среды.')
        self._check_capacity()
        ident = uuid.uuid4().hex
        folder = self.folder / ident
        folder.mkdir()
        job = {'id': ident, 'backend': backend_id, 'fingerprint': state.get('fingerprint'),
            'status': 'queued', 'stage': 'В очереди', 'progress': None, 'error': None, 'result_url': None,
            'created': time.time(), 'prompt': spec['prompt'], 'seed': spec['seed'], 'settings': spec,
            'attempts': 1}
        worker_spec = deepcopy(spec)
        worker_spec['inputs'] = deepcopy(resolved_inputs)
        payload = {'version': 1, 'spec': worker_spec, 'backend': backend, 'output': str(folder / 'result.mp4'),
                   'resources': self.resource_policy.get()}
        if provenance is not None:
            job['provenance'] = deepcopy(provenance)
            payload['provenance'] = deepcopy(provenance)
        self._jobs[ident] = job
        self._payloads[ident] = payload
        save_json(folder / 'request.json', payload)
        self._update(job)
        self._enqueue(job)
        return self._public(job)

    def get(self, ident):
        if ident not in self._jobs: raise KeyError(ident)
        return self._public(self._jobs[ident])

    def benchmark_path(self, ident, window):
        """Expose only a known job's saved benchmark, never a caller-chosen path."""
        if ident not in self._jobs:
            raise KeyError(ident)
        if type(window) is not int or window < 1:
            raise ValueError('Benchmark window must be a positive integer')
        path = self.folder / ident / 'benchmarks' / f'window-{window:06d}.json'
        if not path.is_file():
            raise FileNotFoundError('Benchmark for this window is not available')
        return path

    def benchmark_total_path(self, ident, attempt):
        if ident not in self._jobs:
            raise KeyError(ident)
        if type(attempt) is not int or attempt < 1:
            raise ValueError('Benchmark attempt must be a positive integer')
        path = self.folder / ident / 'benchmarks' / f'total-attempt{attempt}.json'
        if not path.is_file():
            raise FileNotFoundError('Total benchmark for this attempt is not available')
        return path

    def list(self):
        return [self._public(job) for job in sorted(self._jobs.values(),
            key=lambda j: j['created'], reverse=True)[:100]]

    def _read_payload(self, job):
        folder = self.folder / job['id']
        path = folder / 'request.json'
        if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('Не найден сохранённый запрос этой задачи.')
        payload = read_json(path)
        if (not isinstance(payload, dict) or payload.get('version') != 1 or
                not isinstance(payload.get('spec'), dict) or not isinstance(payload.get('backend'), dict)):
            raise ValueError('Сохранённый запрос повреждён или имеет неизвестный формат.')
        if (not isinstance(payload.get('output'), str) or
                Path(payload['output']).resolve() != (folder / 'result.mp4').resolve()):
            raise ValueError('Сохранённый путь результата не соответствует задаче.')
        if type(payload['spec'].get('seed')) is not int or payload['spec']['seed'] < 0:
            raise ValueError('В запросе отсутствует исходный seed.')
        return payload

    def _saved_progress(self, output, payload=None):
        summary = read_checkpoint_summary(output)
        result = {'saved_frames': 0, 'saved_chunks': 0, 'saved_steps': 0, 'total_chunks': 0,
                  'resume_kind': 'restart'}
        if summary is None:
            return result
        result.update(saved_frames=summary['completed_frames'], saved_chunks=summary['completed_chunks'],
                      total_chunks=summary['total_chunks'])
        if result['saved_chunks']:
            result['resume_kind'] = 'chunks'
        directory = checkpoint_directory(output)
        step_path = directory / 'steps' / 'latest.json'
        if not step_path.is_file() or summary['completed_chunks'] == summary['total_chunks']:
            return result
        if step_path.stat().st_size > 1024 * 1024:
            raise ValueError('Сохранение шагов слишком велико или повреждено.')
        state = read_json(step_path)
        if not isinstance(state, dict):
            raise ValueError('Не удалось прочитать сохранение шагов.')
        # Metadata is backend-neutral. The adapter checks tensors, solver and runtime in its worker.
        manifest = read_json(directory / 'manifest.json')
        if (state.get('format') != 'vfx-adapter-step-checkpoint' or state.get('version') != 1 or
                state.get('request_identity') != manifest['request_identity'] or
                type(state.get('chunk')) is not int or state['chunk'] < 1):
            raise ValueError('Сохранение шагов не соответствует этой генерации или повреждено.')
        if state['chunk'] < summary['completed_chunks'] + 1:
            return result  # A completed window can leave its last step checkpoint behind.
        if state['chunk'] > summary['completed_chunks'] + 1:
            raise ValueError('Сохранённые шаги опережают незавершённую часть видео.')
        count, total = state.get('completed_steps'), state.get('total_steps')
        filename = state.get('state_file')
        if (type(count) is not int or type(total) is not int or not 0 < count <= total or
                not isinstance(filename, str) or Path(filename).name != filename or
                not filename.endswith('.safetensors') or not (step_path.parent / filename).is_file()):
            raise ValueError('Сохранение шагов не соответствует этой генерации или повреждено.')
        if payload is not None and (total != payload['spec']['steps'] or
                state.get('seed') != (payload['spec']['seed'] + state['chunk'] - 1) % (2**63)):
            raise ValueError('Сохранённые шаги не соответствуют исходным настройкам.')
        result.update(saved_steps=count, total_steps=total, resume_kind='steps')
        return result

    def _validate_payload(self, payload, *, checkpoint):
        backend, spec = payload['backend'], payload['spec']
        if not isinstance(backend.get('config'), dict):
            raise ValueError('Сохранённые настройки модели повреждены.')
        try:
            plugin = self.registry.get(backend['provider'])
        except KeyError as exc:
            raise ValueError('Сохранённый AI backend больше не доступен.') from exc
        if not self.config.python.is_file():
            raise ValueError('Не найден Python для вычислительной среды.')
        inputs = spec.get('inputs', {})
        if (not isinstance(inputs, dict) or not isinstance(inputs.get('references', []), list) or
                not isinstance(inputs.get('controls', {}), dict)):
            raise ValueError('Сохранённый список материалов повреждён.')
        paths = [inputs.get('source'), inputs.get('mask'), inputs.get('end_frame')]
        paths.extend(inputs.get('references', []))
        paths.extend(inputs.get('controls', {}).values())
        if any(not isinstance(path, str) or not Path(path).is_file() for path in paths if path):
            raise ValueError('Исходный файл удалён. Для продолжения нужны прежние материалы.')
        try:
            plugin.validate(spec, backend['config'])
        except (KeyError, TypeError) as exc:
            raise ValueError('Сохранённые параметры генерации повреждены.') from exc
        state = plugin.status(backend['config'])
        if not state.get('available'):
            raise ValueError(state.get('unavailable_reason', 'Backend is unavailable'))
        if checkpoint:
            validate_resume(Path(payload['output']), spec, backend, plugin.describe(), verify_chunks=False)
        return state

    def _public(self, job):
        result = deepcopy(job)
        waiting = self._waiting_ids()
        worker = next((slot+1 for slot,identity in self._slot_jobs.items()
            if identity==(job['id'],job.get('attempts',1))),None)
        result.update(queue_position=waiting.index(job['id'])+1 if job['id'] in waiting else
            0 if job['status']=='running' else None,worker_id=worker if job['status']=='running' else None)
        result.update(can_resume=False, resume_kind=None, resume_error=None,
                      saved_frames=0, saved_chunks=0, saved_steps=0, total_chunks=0)
        if job['status'] == 'completed':
            return result
        try:
            output = self.folder / job['id'] / 'result.mp4'
            result.update(self._saved_progress(output))
            if job['status'] in ('failed', 'cancelled'):
                payload = self._read_payload(job)
                if checkpoint_directory(output).exists(): self._validate_resume_placement(payload)
                self._validate_payload(payload, checkpoint=checkpoint_directory(output).exists())
                result.update(self._saved_progress(output, payload))
                result['can_resume'] = not self._closing
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result.update(resume_error=str(exc), can_resume=False)
        return result

    def resume(self, ident):
        # Synchronous validation and enqueue keep duplicate clicks atomic on the event loop.
        job = self._jobs[ident]
        if self._closing:
            raise ValueError('Engine is stopping')
        if job['status'] not in ('failed', 'cancelled'):
            raise ValueError('Продолжить можно только остановленную задачу.')
        self._check_capacity()
        payload = self._read_payload(job)
        output = self.folder / ident / 'result.mp4'
        recovering = checkpoint_directory(output).exists()
        if recovering: self._validate_resume_placement(payload)
        state = self._validate_payload(payload, checkpoint=recovering)
        saved = self._saved_progress(output, payload)
        payload['resume'] = recovering
        payload['resources'] = self.resource_policy.get()
        # Only this terminal job's own output is removed; committed RGB/tensors remain untouched.
        output.unlink(missing_ok=True)
        output.with_name('result.partial.mp4').unlink(missing_ok=True)
        save_json(self.folder / ident / 'request.json', payload)
        self._payloads[ident] = payload
        fraction = saved['saved_chunks']
        if saved['saved_steps']:
            fraction += saved['saved_steps'] / saved['total_steps']
        progress = fraction / saved['total_chunks'] * .98 if saved['total_chunks'] else 0
        self._update(job, status='queued', stage='Продолжение в очереди' if recovering else 'Повтор в очереди',
            progress=progress, error=None, result_url=None, cancel_requested=False,
            attempts=job.get('attempts', 1) + 1, fingerprint=state.get('fingerprint'),
            chunk=min(saved['saved_chunks'] + 1, saved['total_chunks'] or 1),
            chunks=saved['total_chunks'], step=saved['saved_steps'])
        self._enqueue(job)
        return self._public(job)

    def cancel(self, ident):
        job = self._jobs[ident]
        if job['status'] == 'queued':
            self._update(job, status='cancelled', stage='Отменено')
            self._payloads.pop(ident, None)
            self._waiting.pop(ident,None)
        elif job['status'] == 'running':
            if not job.get('cancel_requested'):
                self._update(job, stage='Останавливаем…', cancel_requested=True)
                task = self._active_tasks.get((ident,job.get('attempts',1)))
                if task: task.cancel()
        self._slot_changed.set()
        return self._public(job)

    def _update(self, job, **values):
        job.update(values, updated=time.time())
        save_json(self.folder / job['id'] / 'status.json', job)

    @staticmethod
    def _previous_device_count(payload):
        execution = payload.get('execution', {})
        devices = execution.get('cuda_devices') if isinstance(execution, dict) else None
        if devices is None: return 1
        if (not isinstance(devices,list) or len(devices) not in (1,2,4,8) or
                any(type(device) is not int or device < 0 for device in devices) or
                len(set(devices)) != len(devices)):
            raise ValueError('Invalid saved execution GPU group')
        return len(devices)

    def _validate_resume_placement(self, payload):
        count = self._previous_device_count(payload)
        sizes = self.registry.get(payload['backend']['provider']).describe().get('parallel_attention_group_sizes',[1])
        if count > min(self.elastic_max_devices,self.max_workers) or count not in sizes:
            raise ValueError('Продолжение требует прежнего числа GPU: включите соответствующую группу на сервере.')

    def _select_device_group(self, slot, job):
        """Reserve only idle slots; existing jobs are never resized/preempted."""
        if self.elastic_max_devices == 1: return (slot,)
        payload = self._payloads[job['id']]
        backend = payload['backend']
        plugin = self.registry.get(backend['provider'])
        sizes = plugin.describe().get('parallel_attention_group_sizes', [1])
        free = [index for index in range(self.max_workers)
                if index not in self._slot_jobs and index not in self._borrowed_slots]
        if payload.get('resume'):
            count = self._previous_device_count(payload)
            if count > min(self.elastic_max_devices,len(free)) or count not in sizes:
                raise ValueError('Saved denoising continuation requires its original GPU group size')
            return (slot,)+tuple(index for index in free if index != slot)[:count-1]
        spec = payload['spec']
        capacity = backend['config'].get('chunk_frames', plugin.describe().get('default_chunk_frames',17))
        frames = min(spec['frames'], capacity)
        references = len(spec.get('inputs', {}).get('references', []))
        tokens = (spec['width']//16)*(spec['height']//16)*((frames-1)//4+1+references)
        if tokens < self.parallel_min_tokens: return (slot,)
        demand = 1+len(self._waiting_ids())
        allowance = min(self.elastic_max_devices, len(free)//demand)
        count = max((size for size in (1,2,4,8) if size in sizes and size <= allowance), default=1)
        return (slot,)+tuple(index for index in free if index != slot)[:count-1]

    async def _consume(self, slot):
        while not self._closing:
            # A borrowed worker must not remove the FIFO head while another
            # GPU is free. Admission and group reservation have no await gap.
            waiting = self._waiting_ids()
            head = self._payloads.get(waiting[0], {}) if waiting else {}
            required = self._previous_device_count(head) if head.get('resume') else 1
            free = self.max_workers-len(self._slot_jobs)-len(self._borrowed_slots)
            if slot in self._borrowed_slots or self._queue.empty() or required > free:
                self._slot_changed.clear()
                await self._slot_changed.wait()
                continue
            ident, attempt = self._queue.get_nowait()
            claimed = False
            try:
                job = self._jobs[ident]
                if self._waiting.get(ident,(None,None))[0]==attempt:
                    self._waiting.pop(ident,None)
                if job['status'] != 'queued' or job.get('attempts', 1) != attempt: continue
                group = self._select_device_group(slot, job)
                self._device_groups[(ident,attempt)] = group
                for member in group[1:]: self._borrowed_slots[member] = (ident,attempt)
                self._slot_jobs[slot] = (ident,attempt)
                claimed = True
                self._slot_changed.set()
                task = asyncio.create_task(self._execute(job, attempt, slot))
                self._active_tasks[(ident,attempt)] = task
                self._refresh_compatibility()
                try: await task
                except asyncio.CancelledError:
                    if job['status'] not in TERMINAL:
                        if not (self._closing and self.recover_queued and job['status']=='queued'):
                            self._update(job, status='cancelled', stage='Остановлено')
                    if self._closing: raise
            except Exception as error:
                if job['status'] not in TERMINAL:
                    self._update(job,status='failed',stage='Ошибка размещения задачи',error=str(error),progress=None)
                if self._jobs[ident].get('attempts',1)==attempt:
                    self._payloads.pop(ident,None)
                self._slot_changed.set()
            finally:
                if claimed:
                    if self._slot_jobs.get(slot)==(ident,attempt): self._slot_jobs.pop(slot,None)
                    for member in self._device_groups.pop((ident,attempt), ()):
                        if self._borrowed_slots.get(member)==(ident,attempt): self._borrowed_slots.pop(member,None)
                    self._active_tasks.pop((ident,attempt),None)
                    self._refresh_compatibility()
                    if self._jobs[ident].get('attempts', 1) == attempt:
                        self._payloads.pop(ident, None)
                    self._slot_changed.set()
                self._queue.task_done()

    async def _execute(self, job, attempt, slot=0):
        if job['status'] != 'queued' or job.get('attempts', 1) != attempt: return
        folder = self.folder / job['id']
        try:
            # Capture the latest policy when execution starts, including queued/recovered jobs.
            payload = self._payloads[job['id']]
            payload['resources'] = self.resource_policy.get()
            execution_payload = deepcopy(payload)
            execution_payload['execution'] = {'worker_id':slot+1,'cuda_device':self.worker_devices[slot]}
            group = self._device_groups.get((job['id'],attempt), (slot,))
            if len(group) > 1:
                execution_payload['execution'].update(cuda_devices=[self.worker_devices[index] for index in group],
                    reserved_workers=[index+1 for index in group], parallel_min_tokens=self.parallel_min_tokens)
            # Placement metadata is outside backend/spec and cannot change checkpoint identity.
            save_json(folder / 'request.json', execution_payload)
            self._update(job, status='running', stage='Запуск вычислений', resources=payload['resources'],
                         resource_usage=None, resource_limits=None, resource_turbo=None, memory_plan=None,
                         worker_pid=None,worker_reused=False,device_count=len(group))
            def on_event(event):
                if event.get('type') == 'chunk_started':
                    self._update(job, current_chunk_started=time.time(), step=0,
                                 chunk=event['ordinal'],min_work_frames=event.get('min_work_frames',0))
                elif event.get('type') == 'chunk_completed':
                    duration = event.get('seconds')
                    import math
                    if isinstance(duration, (int,float)) and math.isfinite(duration) and duration > 0:
                        timings = dict(job.get('chunk_timings', {}))
                        timings[str(event['ordinal'])] = {'seconds':duration, 'frames':event['frames']}
                        self._update(job, chunk_timings=timings)
                elif event.get('type') == 'worker_process':
                    pid = event.get('pid')
                    if type(pid) is not int or pid <= 0:
                        raise ValueError('Invalid worker process ID')
                    self._update(job,worker_pid=pid,worker_reused=event.get('reused') is True)
                elif event.get('type') == 'stage':
                    context = {key: event[key] for key in ('chunk', 'chunks')
                               if type(event.get(key)) is int and event[key] > 0}
                    if isinstance(event.get('memory_plan'), dict):
                        # Plan is diagnostic metadata, independent from model/checkpoint identity.
                        context['memory_plan'] = json.loads(json.dumps(event['memory_plan'], allow_nan=False))
                    self._update(job, stage=str(event.get('stage', '')), **context)
                elif event.get('type') == 'progress':
                    step, total = event.get('step'), event.get('total')
                    if isinstance(step, int) and isinstance(total, int) and 0 <= step <= total and total > 0:
                        overall = event.get('overall',step/total)
                        self._update(job, stage=event.get('stage',f'Генерация · шаг {step} из {total}'),
                                     progress=max(job.get('progress') or 0,min(.99,overall)),
                                     chunk=event.get('chunk',1),chunks=event.get('chunks',1),step=step,total_steps=total)
                elif event.get('type') == 'checkpoint':
                    completed, total = event.get('completed_chunks'), event.get('total_chunks')
                    if type(completed) is int and type(total) is int and 0 <= completed <= total and total > 0:
                        self._update(job, saved_frames=event.get('completed_frames', 0),
                            saved_chunks=completed, total_chunks=total,
                            chunks=total, chunk=min(completed + 1, total),
                            progress=max(job.get('progress') or 0, completed / total * .98))
                elif event.get('type') == 'resources':
                    values = {'resource_limits': event.get('effective')}
                    if 'usage' in event: values['resource_usage'] = event['usage']
                    if 'turbo' in event: values['resource_turbo'] = event['turbo']
                    self._update(job, **values)
                elif event.get('type') == 'benchmark':
                    report = event.get('report')
                    if (not isinstance(report, dict) or report.get('format') != 'vfx-benchmark' or
                            report.get('version') != 1 or report.get('status') not in ('completed', 'failed', 'cancelled')):
                        raise ValueError('Native worker returned an invalid benchmark report')
                    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False)
                    if len(encoded.encode('utf-8')) > 1024 * 1024:
                        raise ValueError('Native benchmark report exceeds 1 MiB')
                    ordinal = event.get('chunk', job.get('chunk', 1))
                    if type(ordinal) is not int or ordinal < 1:
                        raise ValueError('Native benchmark window is invalid')
                    known_chunks = job.get('chunks')
                    if type(known_chunks) is int and known_chunks > 0 and ordinal > known_chunks:
                        raise ValueError('Native benchmark window exceeds the generation timeline')
                    report = json.loads(encoded)
                    report['engine_context'] = {'job': job['id'], 'window': ordinal, 'attempt': attempt}
                    from .benchmark import write_benchmark
                    write_benchmark(folder / 'benchmarks' / f'window-{ordinal:06d}.json', report)
                    url = f"/api/v1/jobs/{job['id']}/benchmarks/{ordinal}"
                    summaries = [item for item in job.get('benchmarks', []) if item.get('window') != ordinal]
                    summaries.append({'window': ordinal, 'status': report['status'], 'attempt': attempt,
                                      'wall_seconds': report.get('wall_seconds'), 'url': url})
                    self._update(job, benchmark=report, benchmark_url=url, benchmark_window=ordinal,
                                 benchmarks=sorted(summaries, key=lambda value: value['window']))
                elif event.get('type') == 'benchmark_summary':
                    report = event.get('report')
                    if (not isinstance(report, dict) or report.get('format') != 'vfx-benchmark' or
                            report.get('version') != 1 or report.get('status') not in ('completed', 'failed', 'cancelled')):
                        raise ValueError('Native worker returned an invalid total benchmark report')
                    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False)
                    if len(encoded.encode('utf-8')) > 1024 * 1024:
                        raise ValueError('Native total benchmark report exceeds 1 MiB')
                    report = json.loads(encoded)
                    report['engine_context'] = {'job': job['id'], 'attempt': attempt, 'scope': 'worker'}
                    from .benchmark import write_benchmark
                    write_benchmark(folder / 'benchmarks' / f'total-attempt{attempt}.json', report)
                    self._update(job, benchmark_summary=report,
                        benchmark_summary_url=f"/api/v1/jobs/{job['id']}/benchmarks/total/{attempt}")
            await self.executor.run(execution_payload, folder, on_event)
            self._update(job, status='completed', stage='Видео готово', progress=1,
                result_url=f"/api/v1/jobs/{job['id']}/result")
        except asyncio.CancelledError:
            self._update(job, status='cancelled', stage='Остановлено', progress=None)
            (folder / 'result.mp4').unlink(missing_ok=True)
        except Exception as exc:
            self._update(job, status='failed', stage='Ошибка генерации', error=str(exc), progress=None)
            (folder / 'result.mp4').unlink(missing_ok=True)

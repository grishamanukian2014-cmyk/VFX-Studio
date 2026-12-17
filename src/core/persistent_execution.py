"""Owned, sequential subprocesses for server slots; no model imports in HTTP.

The internal protocol references engine-written request files. One subprocess
belongs to one slot/device and is discarded after any failed request, protocol
failure or cancellation. Resource/environment changes also restart that slot.
"""
import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from .configuration import save_json
from .execution import execution_environment
from .resource_limits import resource_environment

_LINE_LIMIT = 2 * 1024 * 1024


@dataclass
class _Worker:
    slot: int
    process: object
    identity: str
    log_path: Path
    log: object
    device: object
    devices: object
    owned_root: object = None
    owned_processes: object = field(default_factory=dict)
    busy: bool = False
    stop_lock: object = field(default_factory=asyncio.Lock)


class PersistentProcessExecutor:
    def __init__(self, python: Path, worker: Path, environment: dict):
        self.python, self.worker = Path(python), Path(worker)
        self.environment = dict(environment)
        self._workers, self._locks = {}, {}
        self._lifecycle_lock = asyncio.Lock()
        self._closed = False

    def status(self):
        workers = [{'id': worker.slot, 'pid': worker.process.pid,
                    'device': worker.device, 'devices': worker.devices,
                    'busy': worker.busy}
                   for _, worker in sorted(self._workers.items())
                   if worker.process.returncode is None]
        return {'mode': 'persistent', 'live_workers': len(workers), 'workers': workers}

    def _environment(self, payload):
        return execution_environment(payload, {**os.environ, **self.environment,
            **resource_environment(payload.get('resources')),
            'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'})

    async def _spawn(self, slot, payload, folder, environment, identity):
        # This lightweight server dependency is required before creating a
        # process; a broken environment must not leave an untracked launcher.
        import psutil
        directory = folder.parent / '_workers'
        directory.mkdir(exist_ok=True)
        path = directory / f'worker-{slot}-{uuid4().hex}.log'
        log = path.open('ab')
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(str(self.python), str(self.worker),
                '--serve', stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=log, limit=_LINE_LIMIT, env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0))
        try:
            # A cancellation must collect the newly created process before it
            # leaves this scope. Otherwise a Windows venv launcher can escape.
            process = await asyncio.shield(spawn)
        except BaseException as error:
            while not spawn.done():
                try: await asyncio.shield(spawn)
                except asyncio.CancelledError: continue
                except BaseException: break
            if not spawn.cancelled() and spawn.exception() is None:
                worker = self._register_worker(slot,spawn.result(),identity,path,log,payload)
                try: await self._discard(worker)
                except BaseException as cleanup: error.add_note(f'Spawn cleanup also failed: {cleanup}')
            log.close()
            raise

        try:
            return self._register_worker(slot,process,identity,path,log,payload)
        except BaseException:
            process.kill()
            await process.wait()
            log.close()
            raise

    def _register_worker(self, slot, process, identity, path, log, payload):
        import psutil
        execution = payload.get('execution', {})
        worker = _Worker(slot, process, identity, path, log,
                         execution.get('cuda_device'), execution.get('cuda_devices'))
        try:
            worker.owned_root = psutil.Process(process.pid)
            # Cache create_time now. psutil's terminate/kill/is_running methods
            # guard against a later reuse of this PID by an unrelated process.
            worker.owned_root.create_time()
            worker.owned_processes[process.pid] = worker.owned_root
        except psutil.NoSuchProcess:
            pass
        self._workers[slot] = worker
        return worker

    @staticmethod
    def _capture_tree(worker, *, suspend=False):
        """Capture only the spawned root and descendants with stable identity.

        Freeze each parent before enumerating its children during forced
        shutdown. The parent can then no longer start a late FFmpeg/Python
        child between enumeration and termination. No process-name matching
        or system-wide process killing is involved.
        """
        import psutil
        pending = list(worker.owned_processes.values())
        seen = set()
        errors, frozen = [], []
        while pending:
            owner = pending.pop(0)
            if owner.pid in seen: continue
            seen.add(owner.pid)
            try:
                if not owner.is_running(): continue
                if suspend:
                    owner.suspend()
                    frozen.append(owner)
                for child in owner.children():
                    # The root's cached create time and explicit parent link
                    # make this an owned descendant, not a recycled PID.
                    if child.ppid() != owner.pid or child.create_time() < owner.create_time(): continue
                    worker.owned_processes[child.pid] = child
                    pending.append(child)
            except psutil.NoSuchProcess:
                continue
            except psutil.Error as error:
                errors.append(error)
        return list(worker.owned_processes.values()), errors, frozen

    @staticmethod
    async def _kill_tree(worker):
        import psutil
        owned, errors, frozen = PersistentProcessExecutor._capture_tree(worker,suspend=True)
        alive = []
        try:
            for owner in reversed(owned):
                try:
                    if owner.is_running(): owner.kill()
                except psutil.NoSuchProcess: pass
                except psutil.Error as error: errors.append(error)
            # psutil.wait_procs is blocking; the asynchronous subprocess waiter
            # reaps our root while this checks any interpreter/FFmpeg child.
            descendants = [owner for owner in owned if owner.pid != worker.process.pid]
            _, candidates = await asyncio.to_thread(psutil.wait_procs,descendants,timeout=5)
            for owner in candidates:
                try:
                    if owner.is_running() and owner.status() != psutil.STATUS_ZOMBIE: alive.append(owner)
                except psutil.NoSuchProcess: pass
        finally:
            # Even cancellation/OS errors must not strand a process we froze.
            # Retain failures so the caller cannot report successful cleanup.
            for owner in frozen:
                try:
                    if owner.is_running(): owner.resume()
                except psutil.NoSuchProcess: pass
                except psutil.Error as error: errors.append(error)
        if alive or errors:
            raise RuntimeError('Unable to terminate owned worker tree: '+
                '; '.join([str(error) for error in errors]+[str(owner.pid) for owner in alive]))

    async def _stop(self, worker, *, graceful=False):
        async with worker.stop_lock:
            process = worker.process
            try:
                self._capture_tree(worker)
                if process.returncode is None and graceful and process.stdin is not None:
                    process.stdin.close()
                    try:
                        await asyncio.wait_for(process.wait(), 5)
                    except asyncio.TimeoutError:
                        pass
                await self._kill_tree(worker)
                await process.wait()
            finally:
                if process.stdin is not None:
                    process.stdin.close()
                worker.log.close()
                if self._workers.get(worker.slot) is worker:
                    self._workers.pop(worker.slot, None)

    async def _discard(self, worker):
        # A second cancellation must not abandon an owned native process.
        cleanup = asyncio.create_task(self._stop(worker))
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                continue
        cleanup.result()

    @staticmethod
    def _tail(path):
        try:
            with path.open('rb') as stream:
                stream.seek(max(0, stream.seek(0, 2) - 5000))
                return stream.read().decode('utf-8', errors='replace').strip()
        except OSError:
            return ''

    async def run(self, payload: dict, folder: Path, on_event):
        folder = Path(folder)
        execution = payload.get('execution', {})
        if not isinstance(execution, dict):
            raise ValueError('Invalid worker execution settings')
        slot = execution.get('worker_id', 1)
        if type(slot) is not int or not 1 <= slot <= 32:
            raise ValueError('Invalid persistent worker slot')
        result = folder / 'result.mp4'
        if Path(payload.get('output', '')).resolve() != result.resolve():
            raise ValueError('Worker output must be the job result.mp4')
        if result.exists():
            raise ValueError('Refusing an existing worker result')
        environment = self._environment(payload)
        identity = hashlib.sha256(json.dumps({'environment': environment,
            'resources': payload.get('resources')}, sort_keys=True, allow_nan=False).encode()).hexdigest()
        lock = self._locks.setdefault(slot, asyncio.Lock())
        async with lock:
            if self._closed:
                raise RuntimeError('Persistent executor is closed')
            async with self._lifecycle_lock:
                if self._closed:
                    raise RuntimeError('Persistent executor is closed')
                requested_slots = execution.get('reserved_workers', [slot])
                if (not isinstance(requested_slots, (list, tuple)) or not requested_slots
                        or slot not in requested_slots or any(type(item) is not int or not 1 <= item <= 32
                                                            for item in requested_slots)
                        or len(set(requested_slots)) != len(requested_slots)):
                    raise ValueError('Invalid reserved persistent worker slots')
                devices = set(execution.get('cuda_devices') or
                              ([execution['cuda_device']] if execution.get('cuda_device') is not None else []))
                collisions = []
                for other_slot, other in self._workers.items():
                    other_devices = set(other.devices or
                                        ([other.device] if other.device is not None else []))
                    group_overlap = bool(devices & other_devices) and (len(devices)>1 or len(other_devices)>1)
                    if other_slot != slot and (other_slot in requested_slots or group_overlap):
                        if other.busy:
                            raise RuntimeError('GPU reservation overlaps an active persistent worker')
                        collisions.append(other)
                # An idle process can still own resident model tensors on a GPU
                # now borrowed by another slot/group. Release them before spawn.
                for other in collisions:
                    await self._discard(other)
                worker = self._workers.get(slot)
                reused = bool(worker and worker.process.returncode is None and worker.identity == identity)
                if worker and not reused:
                    await self._discard(worker)
                    worker = None
                if worker is None:
                    worker = await self._spawn(slot, payload, folder, environment, identity)
                worker.busy = True
            log_path = folder / 'engine.log'
            try:
                if self._closed:
                    raise RuntimeError('Persistent executor is closed')
                request_id = uuid4().hex
                save_json(folder / 'request.json', payload)
                with log_path.open('ab') as log:
                    log.write(f'\n--- Attempt {time.time():.3f}; resume={bool(payload.get("resume"))}; '
                              f'persistent_pid={worker.process.pid}; reused={reused} ---\n'.encode())
                on_event({'type': 'worker_process', 'pid': worker.process.pid, 'reused': reused})
                message = {'version': 1, 'id': request_id,
                           'request': str((folder / 'request.json').resolve())}
                worker.process.stdin.write((json.dumps(message) + '\n').encode())
                await worker.process.stdin.drain()
                backend_error = None
                while True:
                    try:
                        line = await worker.process.stdout.readline()
                    except (ValueError, asyncio.LimitOverrunError) as exc:
                        raise RuntimeError('Persistent worker exceeded protocol line limit') from exc
                    if not line:
                        detail = self._tail(worker.log_path)
                        raise RuntimeError(backend_error or detail or 'Persistent worker exited before completing the request')
                    try:
                        envelope = json.loads(line)
                    except (ValueError, UnicodeError) as exc:
                        raise RuntimeError('Invalid persistent worker protocol JSON') from exc
                    if (not isinstance(envelope, dict) or envelope.get('version') != 1
                            or envelope.get('id') != request_id):
                        raise RuntimeError('Persistent worker response belongs to another request')
                    if envelope.get('done') is True:
                        if envelope.get('ok') is not True:
                            raise RuntimeError(backend_error or str(envelope.get('error') or 'Persistent worker request failed'))
                        if not result.is_file() or result.stat().st_size == 0:
                            raise RuntimeError('Persistent worker completed without a video result')
                        break
                    event = envelope.get('event')
                    if not isinstance(event, dict):
                        raise RuntimeError('Invalid persistent worker event')
                    if event.get('type') == 'error':
                        backend_error = str(event.get('message', 'Worker error'))
                    on_event(event)
            except BaseException as error:
                try:
                    await self._discard(worker)
                except BaseException as cleanup_error:
                    error.add_note(f'Persistent worker cleanup also failed: {cleanup_error}')
                detail = self._tail(worker.log_path)
                if detail:
                    try:
                        with log_path.open('ab') as log:
                            log.write(('\n--- Worker diagnostic tail ---\n' + detail + '\n').encode('utf-8'))
                    except OSError as log_error:
                        error.add_note(f'Worker diagnostic log could not be written: {log_error}')
                raise
            finally:
                worker.busy = False
                (folder / 'result.partial.mp4').unlink(missing_ok=True)

    async def close(self):
        self._closed = True
        # A spawning subprocess cannot escape the close snapshot.
        async with self._lifecycle_lock:
            workers = list(self._workers.values())
        results = await asyncio.gather(*(self._stop(worker, graceful=not worker.busy)
                                         for worker in workers), return_exceptions=True)
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            raise RuntimeError('Failed to close persistent workers: ' + '; '.join(map(str, failures)))

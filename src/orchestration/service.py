"""Application coordination over existing jobs, assets and immutable world data.

No generator implementation, tensor or transport dependency belongs here.
"""
import asyncio
from copy import deepcopy
from pathlib import Path
import secrets
import uuid

from core.input_dependencies import content_key, file_fingerprint
from core.resolution import normalize


class CoordinatorBusy(ValueError):
    pass


class DirectorService:
    def __init__(self, store, config, registry, assets, jobs, *, validate_spec=lambda value:value,
                 edge_jobs=None, edit_jobs=None, contour_lock=None):
        self.store, self.config, self.registry = store, config, registry
        self.assets, self.jobs, self.validate_spec = assets, jobs, validate_spec
        self.edge_jobs,self.edit_jobs = edge_jobs,edit_jobs
        self.contour_lock = contour_lock or asyncio.Lock()
        self._lock = asyncio.Lock()
        self._ai_task = None
        self._ai_planner = None
        self._release_pending = None
        from .runtime import OllamaRuntime
        self._runtime = OllamaRuntime(config.coordinator)

    @property
    def ai_busy(self):
        task = self._ai_task
        if task is not None:
            if not task.done(): return True
            if not task.cancelled():
                error = task.exception()
                if error is not None and getattr(error,'requires_release',False):
                    self._release_pending = self._ai_planner
        return self._release_pending is not None

    def _ollama(self, model=None):
        from . import OllamaPlanner
        settings = self.config.coordinator
        return OllamaPlanner(base_url=settings.get('base_url','http://127.0.0.1:11434'),
            model=model if model is not None else settings.get('model',''),
            timeout_seconds=settings.get('timeout_seconds',120),
            context_tokens=settings.get('context_tokens',16384),output_tokens=settings.get('output_tokens',2048),
            thinking=settings.get('thinking',False))

    async def status(self):
        runtime = await asyncio.to_thread(self._runtime.ensure_running)
        status = await asyncio.to_thread(self._ollama().status)
        return dict(status, busy=self.ai_busy, generator_busy=self.jobs.has_pending,
                    release_required=self._release_pending is not None,
                    release_model=getattr(self._release_pending,'model',None),
                    manual_available=True, semantic_quality='not_evaluated',runtime=runtime)

    async def release(self):
        async with self._lock:
            task = self._ai_task
            if task is not None and not task.done(): raise CoordinatorBusy('Ollama ещё выполняет запрос.')
            _ = self.ai_busy  # Resolve a completed request's failed-release state.
            if self._release_pending is None: return {'released':False,'reason':'No coordinator model is awaiting release'}
            result = await asyncio.to_thread(self._release_pending.unload)
            self._release_pending = self._ai_planner = self._ai_task = None
            return dict(result,released=True)

    @staticmethod
    def _selected_ids(spec):
        inputs = spec.get('inputs',{})
        ids = [inputs.get('source'),inputs.get('mask'),inputs.get('end_frame')]
        ids.extend(inputs.get('references',[]))
        ids.extend(inputs.get('controls',{}).values())
        return tuple(sorted(set(value for value in ids if value)))

    def _fingerprints(self, spec, metadata, dependency_ids=()):
        result = {}
        for ident in sorted(set(self._selected_ids(spec)) | set(dependency_ids)):
            item = metadata.get(ident)
            if item is None: raise ValueError('Материал удалён: '+ident)
            result[ident] = file_fingerprint(Path(item['path']))
        return result

    async def _normalize_media(self, spec, capabilities):
        # Resolve managed IDs/roles first, without testing the placeholder
        # duration inserted by HTTP validation. Decode the actual primary
        # video, as JobService does, instead of trusting cached dimensions.
        paths = self.assets.resolve(dict(spec,frames=1))
        return await asyncio.to_thread(normalize,spec,capabilities,inputs=paths)

    async def prepare(self, project_id, revision_id, shot_id, *, planner='manual', model=None, settings=None):
        if planner not in ('manual','ollama'): raise ValueError('Неизвестный планировщик')
        async with self._lock:
            if self.ai_busy: raise CoordinatorBusy('Центральное ядро ещё завершает запрос к Ollama.')
            revision = await asyncio.to_thread(self.store.get_revision,project_id,revision_id)
            settings = deepcopy(settings or {})
            backend_id = settings.pop('backend',None) or self.config.default_backend
            if backend_id not in self.config.backends: raise ValueError('Unknown backend')
            backend = deepcopy(self.config.backends[backend_id])
            plugin = self.registry.get(backend['provider'])
            capabilities = plugin.describe()
            metadata = deepcopy(self.assets.items)
            if planner == 'ollama':
                if self.jobs.has_pending:
                    raise CoordinatorBusy('Дождитесь завершения генерации перед загрузкой AI-планировщика.')
                await asyncio.to_thread(self._runtime.ensure_running)
                implementation = self._ollama(model)
            else:
                from . import ManualPlanner
                implementation = ManualPlanner()
            async def build():
                return await self._prepare_plan(implementation,revision,shot_id,backend_id,backend,
                                                plugin,capabilities,settings,metadata)
            task = asyncio.create_task(build())
            if planner == 'ollama':
                self._ai_planner = implementation
                self._ai_task = task
            # Keep the lease through actual LLM release, CPU preparation and
            # prompt validation even when the requesting browser disconnects.
            plan = await asyncio.shield(task)
            return await asyncio.to_thread(self.store.save_plan,project_id,revision_id,plan)

    async def _prepare_plan(self,implementation,revision,shot_id,backend_id,backend,plugin,capabilities,settings,metadata):
        plan = await asyncio.to_thread(implementation.build,revision['document'],shot_id,
            scene_revision=revision['id'],backend=backend_id,capabilities=capabilities,settings=settings,assets=metadata)
        dependency_ids = []
        request = plan.get('preparation_request',{})
        if request.get('steps'):
            from .preparation import run_preparations
            if self.edge_jobs is None or self.edit_jobs is None:
                raise ValueError('CPU preparation services are unavailable; no prepared output was fabricated.')
            original_ids = [step['source'] for step in request['steps']
                            if step.get('source') and not step['source'].startswith('step:')]
            before = await asyncio.to_thread(self._fingerprints,{'inputs':{}},metadata,original_ids)
            async def contour_export(scene,**params):
                from core.scene_controls import export_control
                return await export_control(self.assets,self.contour_lock,scene,
                    project_id=revision['project_id'],revision_id=revision['id'],**params)
            prepared = await run_preparations(request['steps'],document=revision['document'],shot_id=shot_id,
                assets=self.assets,edge_jobs=self.edge_jobs,edit_jobs=self.edit_jobs,contour_export=contour_export)
            dependency_ids = prepared['dependency_ids']
            metadata = deepcopy(self.assets.items)
            after = await asyncio.to_thread(self._fingerprints,{'inputs':{}},metadata,original_ids)
            if before!=after: raise ValueError('Исходные материалы изменились во время подготовки. Подготовьте план заново.')
            plan = await asyncio.to_thread(implementation.materialize,plan,revision['document'],shot_id,
                scene_revision=revision['id'],backend=backend_id,capabilities=capabilities,settings=settings,assets=metadata,
                output_asset=prepared['outputs'][request['output_step']])
            plan['preparations'] = prepared['trace']
            plan['preparation_dependency_ids'] = dependency_ids
            refine = getattr(implementation,'refine_visual_prompt',None)
            needs_refine = getattr(implementation,'needs_visual_refinement',None)
            if callable(refine) and callable(needs_refine) and needs_refine(plan):
                plan = await asyncio.to_thread(refine,plan)
        spec = self.validate_spec(plan['spec'])
        spec = await self._normalize_media(spec,capabilities)
        if spec['seed'] < 0: spec['seed'] = secrets.randbelow(2**53)
        plugin.validate(spec,backend['config'])
        self.assets.resolve(spec)
        probe = getattr(plugin,'check_prompt_budget',None)
        if callable(probe):
            for attempt in range(2):
                budget = await asyncio.to_thread(probe,spec['prompt'],backend['config'],self.config.python,
                                                negative_prompt=spec.get('negative_prompt',''))
                plan['token_budget'] = budget
                if budget.get('status')!='checked' or budget.get('fits'): break
                if attempt==0 and plan.get('ai') and callable(getattr(implementation,'revise_prompt',None)):
                    plan['spec'] = spec
                    plan = await asyncio.to_thread(implementation.revise_prompt,plan,budget)
                    spec = self.validate_spec(plan['spec'])
                    spec = await self._normalize_media(spec,capabilities)
                    plugin.validate(spec,backend['config'])
                    continue
                from . import PlanValidationError
                raise PlanValidationError('Задание превышает лимит текстового кодировщика. '
                    f"Основной prompt: {budget['tokens']}, negative: {budget.get('negative_tokens',0)}; лимит {budget['limit']}. "
                    'После проверки текст не был обрезан.',code='prompt_token_budget_exceeded')
            if budget.get('status')=='checked':
                plan['warnings'] = [message for message in plan.get('warnings',[])
                                    if 'text-encoder token budget has not been measured' not in message]
        plan['spec'] = spec
        plan['input_fingerprints'] = await asyncio.to_thread(self._fingerprints,spec,metadata,dependency_ids)
        plan['backend_capabilities_key'] = content_key(capabilities)
        plan['backend_config_key'] = content_key(backend)
        plan['backend_fingerprint'] = plugin.status(backend['config']).get('fingerprint')
        plan['execution_key'] = content_key({'spec':spec,'files':plan['input_fingerprints'],
                                             'backend':plan['backend_config_key']})
        plan['quality'] = {'semantic':'not_evaluated','temporal':'not_evaluated'}
        return plan

    async def execute(self, project_id, plan_id):
        async with self._lock:
            if self.ai_busy: raise CoordinatorBusy('Ollama ещё использует ресурсы планирования.')
            record = await asyncio.to_thread(self.store.get_plan,project_id,plan_id)
            plan = record['plan']
            spec = self.validate_spec(deepcopy(plan['spec']))
            backend_id = spec.get('backend') or self.config.default_backend
            if backend_id not in self.config.backends: raise ValueError('Backend removed; prepare a new plan')
            backend = self.config.backends[backend_id]
            plugin = self.registry.get(backend['provider'])
            if content_key(backend) != plan.get('backend_config_key'):
                raise ValueError('Конфигурация генератора изменилась. Подготовьте новый план.')
            if callable(getattr(plugin,'check_prompt_budget',None)) and plan.get('token_budget',{}).get('status')!='checked':
                raise ValueError('Сначала установите runtime/токенизатор модели и подготовьте план с проверенным лимитом текста.')
            if content_key(plugin.describe()) != plan['backend_capabilities_key']:
                raise ValueError('Возможности генератора изменились. Подготовьте новый план.')
            if plugin.status(backend['config']).get('fingerprint') != plan['backend_fingerprint']:
                raise ValueError('Модель или конфигурация изменились. Подготовьте новый план.')
            metadata = deepcopy(self.assets.items)
            # JobRequest deliberately resets client-supplied video geometry.
            # Restore it from the actual file before duration validation, and
            # ensure a saved plan still describes exactly what will be queued.
            spec = await self._normalize_media(spec,plugin.describe())
            if any(spec[name] != plan['spec'][name] for name in ('width','height','frames','fps')):
                raise ValueError('Параметры видео изменились после подготовки. Подготовьте новый план.')
            current = await asyncio.to_thread(self._fingerprints,spec,metadata,plan.get('preparation_dependency_ids',()))
            if current != plan['input_fingerprints']:
                raise ValueError('Материалы изменились после подготовки. Подготовьте новый план.')
            resolved = self.assets.resolve(spec)
            run_id = uuid.uuid4().hex
            provenance = {'project_id':project_id,'scene_revision':record['revision_id'],
                'plan_id':plan_id,'run_id':run_id,'shot_id':plan['shot_id'],
                'planner':plan['planner']}
            # No await between enqueue and durable lineage link: the queue
            # cannot start this worker until the link is saved or it is cancelled.
            job = self.jobs.submit(spec,resolved,provenance=provenance)
            try: run = self.store.link_run(project_id,plan_id,job['id'],run_id=run_id)
            except BaseException:
                self.jobs.cancel(job['id'])
                raise
            return {'run':run,'job':job}

    def runs(self, project_id):
        result = []
        for run in self.store.runs(project_id):
            try: job = self.jobs.get(run['job_id'])
            except KeyError: job = None
            result.append(dict(run,job=job,quality={'semantic':'not_evaluated','temporal':'not_evaluated'}))
        return result

    async def close(self):
        task = self._ai_task
        if task is not None and not task.done():
            # Ollama's HTTP call has its own finite timeout and keep_alive=0.
            await asyncio.gather(asyncio.shield(task),return_exceptions=True)
        await asyncio.to_thread(self._runtime.close)

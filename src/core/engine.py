"""Synchronous inference orchestration, shared by CLI and isolated workers."""
from dataclasses import dataclass, replace
from pathlib import Path
from .model_adapter import Control, GenerationRequest, FrameAnchor, Video
from .configuration import save_json
from .timeline import windows, window_count, window_capacity
from .generation_checkpoint import GenerationCheckpoint


def _prefetch_resources():
    """Best-effort admission telemetry, without importing any model runtime.

    Missing telemetry disables speculative decoding; it never prevents the
    foreground from processing a window. Workers may provide their live RAM
    ceiling with the resource_snapshot hook instead of this static fallback.
    """
    import os
    from .resource_limits import GIB, system_resources
    try:
        resources = system_resources()
        resources['reserve_bytes'] = int(os.environ.get('VFX_RAM_RESERVE_BYTES', 2*GIB))
        resources['resident_limit_bytes'] = int(os.environ.get('VFX_RAM_LIMIT_BYTES', 0))
        if resources['resident_limit_bytes']:
            import psutil
            resources['resident_bytes'] = psutil.Process().memory_info().rss
        return resources
    except (ImportError, OSError, RuntimeError, ValueError):
        return {}


def _prefetch_headroom(snapshot):
    """Extra CPU bytes permitted for one optional decoder, or zero if unknown."""
    from .resource_limits import GIB, MIB
    try:
        resources = snapshot()
        if not isinstance(resources, dict) or resources.get('critical'):
            return 0
        available = resources.get('available_ram_bytes')
        reserve = resources.get('reserve_bytes', 2*GIB)
        if type(available) is not int or available < 0 or type(reserve) is not int or reserve < 0:
            return 0
        headroom = available-reserve
        commit = resources.get('available_commit_bytes')
        if commit is not None:
            if type(commit) is not int or commit < 0:
                return 0
            headroom = min(headroom, commit-reserve)
        limit = resources.get('resident_limit_bytes', 0)
        if type(limit) is not int or limit < 0:
            return 0
        if limit:
            resident = resources.get('resident_bytes')
            if type(resident) is not int or resident < 0:
                return 0
            # A manual/dynamic worker ceiling also reserves modest decoder
            # scratch space. Physical RAM alone must not override that limit.
            headroom = min(headroom, limit-resident-min(256*MIB, limit//16))
        return max(0, headroom)
    except (OSError, RuntimeError, ValueError):
        return 0


@dataclass(frozen=True)
class VideoFileResult:
    path: Path
    frame_count: int
    fps: float
    backend_id: str
    seed: int


class VFXEngine:
    def __init__(self, registry, *, resource_snapshot=None, adapter_session=None):
        self.registry = registry
        self.resource_snapshot = resource_snapshot or _prefetch_resources
        self.adapter_session = adapter_session

    def generate(self, spec: dict, backend: dict, output: Path, emit=lambda event: None, *, resume=False):
        output = Path(output)
        plugin = self.registry.get(backend['provider'])
        from .resolution import normalize
        capabilities = plugin.describe()
        spec = normalize(spec, capabilities)
        emit({'type': 'resolution', 'width': spec['width'], 'height': spec['height'],
              'frames': spec['frames'], 'fps': spec['fps']})
        plugin.validate(spec, backend['config'])
        state = plugin.status(backend['config'])
        if not state.get('available'):
            raise ValueError(state.get('unavailable_reason', 'Backend is unavailable'))
        if output.exists() or output.suffix.lower() != '.mp4':
            raise ValueError('Choose a new .mp4 output file')
        total = spec['frames']
        capacity = window_capacity(spec, backend, capabilities)
        multiple, offset = capabilities.get('frame_multiple',1), capabilities.get('frame_offset',1)
        first_window = next(windows(total,capacity,multiple,offset))
        chunks = window_count(total,capacity)
        inputs = spec.get('inputs', {})
        if (chunks>1 or inputs.get('end_frame')) and not capabilities.get('frame_anchors',False):
            raise ValueError('This backend does not support temporal frame anchors')
        checkpoint = GenerationCheckpoint(output, spec, backend, capabilities, resume=resume)
        emit({'type': 'checkpoint', **checkpoint.summary})
        context = {'chunk':1, 'chunks':chunks}
        def stage(event):
            event = dict(event)
            if event.get('type') == 'benchmark': event.update(context)
            if event.get('type')=='stage':
                event.update(context)
                event['stage'] = f"Часть {context['chunk']}/{chunks} · "+event['stage']
            emit(event)
        base = GenerationRequest(spec['prompt'], spec['width'], spec['height'], first_window.padded,
            spec['fps'], spec['seed'], spec['steps'], spec['guidance'], spec.get('negative_prompt', ''))
        from .media import read_video, read_reference, VideoStreamWriter
        previous = checkpoint.last_frame()
        adapter = None
        preparation_pool = None
        failure = None
        backend_id = checkpoint.manifest['backend_id']
        try:
            if checkpoint.manifest['completed_chunks'] < chunks:
                reused = False
                if self.adapter_session is None:
                    adapter = plugin.create(backend['config'], spec.get('options', {}))
                else:
                    # The native memory plan uses geometry and reference count
                    # before load. Reload on a changed shape instead of applying
                    # a smaller job's admission plan to a larger workload.
                    workload = {'width':base.width, 'height':base.height,
                        'window_frames':base.frame_count, 'capacity':capacity, 'fps':base.fps,
                        'references':len(inputs.get('references', [])),
                        'source':bool(inputs.get('source')), 'mask':bool(inputs.get('mask')),
                        'controls':sorted(inputs.get('controls', {})),
                        'end_frame':bool(inputs.get('end_frame'))}
                    adapter,reused = self.adapter_session.acquire(plugin,backend,
                        spec.get('options', {}),
                        state.get('residency_fingerprint',state.get('fingerprint')),workload)
                adapter.set_event_callback(stage)
                adapter.validate(base)
                references = tuple(read_reference(Path(p)) for p in inputs.get('references', []))
                end_frame = read_reference(Path(inputs['end_frame'])) if inputs.get('end_frame') else None
                loaded = reused
                if reused:
                    stage({'type':'stage','stage':'Модель уже загружена в рабочем процессе',
                           'model_reused':True})
                pending_windows = iter((ordinal, window) for ordinal, window in
                    enumerate(windows(total,capacity,multiple,offset),1)
                    if ordinal > checkpoint.manifest['completed_chunks'])
                # Account only for actual streams; padding aliases the final
                # immutable Frame and does not duplicate its pixel storage.
                channels = (3*bool(inputs.get('source')) + bool(inputs.get('mask')) +
                            3*len(inputs.get('controls',{})))
                prepared_bytes = base.width*base.height*capacity*channels
                def can_prefetch():
                    # Allow twice the decoded payload for frames and conversion
                    # scratch space. Codec buffers depend on source geometry,
                    # so admission also keeps a separate system/worker reserve.
                    return prepared_bytes > 0 and 2*prepared_bytes < _prefetch_headroom(self.resource_snapshot)
                def prepare_window(window, speculative=False):
                    if speculative and not can_prefetch():
                        return None
                    def decode(path,**kwargs):
                        if not path: return None
                        video = read_video(Path(path),base.width,base.height,window.count,base.fps,
                            start_frame=window.start,**kwargs)
                        return Video(video.frames+(video.frames[-1],)*(window.padded-window.count),video.fps)
                    return {'source': decode(inputs.get('source')),
                        'generation_mask': decode(inputs.get('mask'),mask=True,
                                                  black_generates=spec.get('black_generates',False)),
                        'controls': tuple(Control(kind,decode(path)) for kind,path in inputs.get('controls',{}).items())}
                # Keep only the current and next metadata item, even for very
                # long videos. At most one future owns decoded CPU frames.
                # Anchors are attached after the previous final output exists.
                pending = None
                current = next(pending_windows, None)
                while current is not None:
                    ordinal, window = current
                    following = next(pending_windows, None)
                    context['chunk'] = ordinal
                    import time
                    chunk_started = time.monotonic()
                    minimum = capabilities.get('min_inference_frames',0)
                    work_frames = max(window.padded,minimum) if minimum else window.count
                    stage({'type':'chunk_started','ordinal':ordinal,'frames':work_frames,'min_work_frames':minimum})
                    stage({'type':'stage','stage':f'Подготовка кадров {window.start+1}–{window.start+window.count}'})
                    prepared = pending.result() if pending is not None else prepare_window(window)
                    pending = None
                    # A pressure change between scheduling and actual decoding
                    # can decline speculation. Decode normally when needed.
                    if prepared is None:
                        prepared = prepare_window(window)
                    anchors = [FrameAnchor(0,previous)] if previous else []
                    if window.final and end_frame:
                        anchors.extend(FrameAnchor(i,end_frame) for i in range(window.count-1,window.padded))
                    request = replace(base,frame_count=window.padded,seed=(base.seed+ordinal-1)%(2**63),
                        **prepared,
                        references=references,anchors=tuple(anchors))
                    del prepared
                    adapter.validate(request)
                    set_checkpoint_context = getattr(adapter, 'set_checkpoint_context', None)
                    if callable(set_checkpoint_context):
                        set_checkpoint_context({'directory': checkpoint.directory / 'steps',
                            'request_identity': checkpoint.manifest['request_identity'],
                            'chunk': ordinal, 'seed': request.seed, 'resume': resume})
                    if not loaded:
                        stage({'type':'stage','stage':'Загрузка модели'})
                        configure = getattr(adapter, 'configure_workload', None)
                        if callable(configure): configure(request)
                        adapter.load(); loaded = True
                        if self.adapter_session is not None:
                            self.adapter_session.mark_loaded(adapter)
                    # Decide after model loading, and again for every window;
                    # RAM left before UMT5 loading is not an inference budget.
                    if following is not None and can_prefetch():
                        if preparation_pool is None:
                            from concurrent.futures import ThreadPoolExecutor
                            preparation_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='vfx-video-prefetch')
                        pending = preparation_pool.submit(prepare_window,following[1],True)
                    def progress(step,steps):
                        emit({'type':'progress','step':step,'total':steps,'chunk':ordinal,'chunks':chunks,
                              'overall':((ordinal-1)+step/steps)/chunks*.98,
                              'stage':f'Часть {ordinal}/{chunks} · шаг {step}/{steps}'})
                    result = adapter.generate(request,progress)
                    if len(result.video.frames)!=window.padded or result.video.fps!=base.fps:
                        raise RuntimeError('Backend returned an unexpected timeline')
                    if any((f.width,f.height,f.mode)!=(base.width,base.height,'RGB') for f in result.video.frames):
                        raise RuntimeError('Backend returned an unexpected frame format')
                    if not isinstance(result.backend_id,str) or not result.backend_id:
                        raise RuntimeError('Backend returned an invalid result identity')
                    backend_id = result.backend_id
                    valid = result.video.frames[:window.count]
                    checkpoint.commit(ordinal,valid,backend_id,result.audio)
                    stage({'type':'chunk_completed', 'ordinal':ordinal, 'frames':work_frames,
                           'seconds':time.monotonic()-chunk_started})
                    previous = valid[-1]
                    del result,request,valid
                    emit({'type':'checkpoint', **checkpoint.summary})
                    emit({'type':'progress','step':base.steps,'total':base.steps,'chunk':ordinal,'chunks':chunks,
                          'overall':ordinal/chunks*.98,'stage':f'Сохранено кадров: {checkpoint.summary["completed_frames"]}/{total}'})
                    current = following
                if self.adapter_session is None:
                    finished_adapter,adapter = adapter,None
                    finished_adapter.unload()
            # Export only committed lossless windows. A single RGB frame is read at a time.
            context['chunk'] = chunks
            stage({'type':'stage','stage':'Запись сохранённых кадров в MP4'})
            with VideoStreamWriter(output,base.width,base.height,base.fps) as writer:
                for ordinal in range(1,chunks+1):
                    for index,frame in enumerate(checkpoint.frames(ordinal)):
                        if ordinal == 1 or index > 0:
                            writer.append(frame)
                if writer.count!=total: raise RuntimeError('Unexpected exported frame count')
                stage({'type':'stage','stage':'Завершение записи MP4'})
            from .audio import mux_checkpoint_audio
            mux_checkpoint_audio(output,checkpoint)
            save_json(output.with_suffix('.json'), {'version': 1, 'request': spec,
                'backend': backend, 'result_backend': backend_id, 'seed': base.seed,
                'timeline':{'frames':total,'fps':base.fps,'chunk_frames':capacity,'chunks':chunks,'overlap':1}})
            return VideoFileResult(output,total,base.fps,backend_id,base.seed)
        except BaseException as error:
            failure = error
            raise
        finally:
            cleanup_errors = []
            if preparation_pool is not None:
                try:
                    preparation_pool.shutdown(wait=True,cancel_futures=True)
                except BaseException as error:
                    cleanup_errors.append(error)
            if adapter is not None:
                try:
                    if self.adapter_session is None:
                        adapter.unload()
                    else:
                        self.adapter_session.release(adapter,success=failure is None and not cleanup_errors)
                except BaseException as error:
                    cleanup_errors.append(error)
            if cleanup_errors:
                primary = failure or cleanup_errors[0]
                for error in cleanup_errors:
                    if error is not primary:
                        primary.add_note(f'Engine cleanup also failed: {error}')
                if failure is None:
                    raise primary

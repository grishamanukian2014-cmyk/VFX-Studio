"""HTTP transport and static client. Model-specific behavior lives in plugins."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import re
import secrets
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, APIRouter, Header
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict, model_validator
from core.assets import AssetStore
from core.directory_lock import DirectoryLock
from core.execution import LocalProcessExecutor
from core.jobs import JobService
from core.edge_jobs import EdgeJobs
from core.edges import CannySettings, preview as edge_preview_image
from core.edit_jobs import EditJobs
from core.video_editor import EditSettings
from core.blender_bridge import BlenderBridge, validated_preview, MAX_PREVIEW_BYTES
from core.tracking import MAX_TRACKING_BYTES
from core.resource_policy import ResourcePolicy
from core.input_watcher import InputWatcher
from core.progressive import ProgressiveStore, frame_png


class BlenderSessionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scene: str = Field(default='Blender', max_length=256)
    frame_start: int = Field(default=1, ge=-1048574, le=1048574)
    frame_end: int = Field(default=250, ge=-1048574, le=1048574)


class TimelineClipInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str | None = None
    generation: str | None = None
    ordinal: int | None = Field(default=None,ge=1)
    start: float = Field(default=0,ge=0,le=21600,allow_inf_nan=False)
    in_point: float = Field(default=0,ge=0,allow_inf_nan=False)
    out_point: float = Field(gt=0,allow_inf_nan=False)
    track: int = Field(default=0,ge=0,le=3)
    volume: float = Field(default=1,ge=0,le=3,allow_inf_nan=False)
    mute: bool = False


class TimelineEditInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    clips: list[TimelineClipInput] = Field(min_length=1,max_length=32)
    width: int = Field(default=1280,ge=32,le=3840)
    height: int = Field(default=720,ge=32,le=3840)
    fps: float = Field(default=24,ge=1,le=120,allow_inf_nan=False)
    crf: int = Field(default=18,ge=12,le=30)


class BlenderStateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['live','rendering','uploading','completed','stopped','error'] | None = None
    frame: int | None = Field(default=None, ge=-1048574, le=1048574)
    frame_start: int | None = Field(default=None, ge=-1048574, le=1048574)
    frame_end: int | None = Field(default=None, ge=-1048574, le=1048574)
    message: str | None = Field(default=None, max_length=2000)
    asset_id: str | None = Field(default=None, pattern=r'^[0-9a-f]{32}$')
    prompt: str | None = Field(default=None, max_length=10000)


class Inputs(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str | None = None
    mask: str | None = None
    references: list[str] = Field(default_factory=list, max_length=8)
    end_frame: str | None = None
    controls: dict[str, str] = Field(default_factory=dict, max_length=16)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    backend: str | None = None
    prompt: str = Field(min_length=1, max_length=10000)
    negative_prompt: str = Field(default='', max_length=10000)
    inputs: Inputs = Field(default_factory=Inputs)
    width: int | None = Field(default=None, ge=16, le=1920)
    height: int | None = Field(default=None, ge=16, le=1920)
    frames: int = Field(default=81, ge=1)
    chunk_seconds: float = Field(default=10, gt=0, le=10, allow_inf_nan=False)
    match_source: bool = True
    fps: float = Field(default=16, gt=0, le=240, allow_inf_nan=False)
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance: float | None = Field(default=None, ge=1, le=20, allow_inf_nan=False)
    seed: int = Field(default=-1, ge=-1, le=2**53-1)
    black_generates: bool = True
    options: dict[str, str | int | float | bool] = Field(default_factory=dict, max_length=32)

    @model_validator(mode='before')
    @classmethod
    def source_owns_resolution(cls, values):
        # Old clients may still send stale/invalid size fields. For a video
        # request only the imported file determines geometry.
        if isinstance(values, dict):
            inputs = values.get('inputs')
            if isinstance(inputs, dict) and (inputs.get('source') or inputs.get('controls')):
                values = dict(values, width=None, height=None)
                if values.get('match_source',True) is True:
                    values.update(frames=81,fps=16)
                return values
        return values


class ResourceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    ram_limit_gb: float = Field(default=0, ge=0, le=65536, allow_inf_nan=False)
    cpu_percent: int = Field(default=100, ge=1, le=100)
    cpu_threads: int = Field(default=0, ge=0, le=65536)
    turbo_enabled: bool = False
    turbo_reserve_gb: float = Field(default=2, ge=.5, le=65536, allow_inf_nan=False)
    turbo_cpu_target: int = Field(default=95, ge=10, le=99)


class EditInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str | None = None
    generation: str | None = None


class EditRequest(EditInput):
    settings: EditSettings = Field(default_factory=EditSettings)


class EdgeRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str
    frame: int = Field(default=0, ge=0)
    low: float = Field(default=100, ge=0, le=2040)
    high: float = Field(default=200, ge=0, le=2040)
    blur: int = Field(default=5, ge=0, le=31)
    sigma: float = Field(default=1, ge=0, le=10)
    aperture: int = Field(default=3)
    l2: bool = True
    contrast: float = Field(default=1, ge=.1, le=4)
    brightness: int = Field(default=0, ge=-100, le=100)
    clahe: bool = False
    clahe_clip: float = Field(default=2, ge=1, le=10)
    thickness: int = Field(default=1, ge=1, le=9)
    close_gaps: int = Field(default=0, ge=0, le=5)
    invert: bool = False
    long_side: int = Field(default=0, ge=0, le=3840)
    fps: float = Field(default=0, ge=0, le=120)
    start: float = Field(default=0, ge=0, le=86400)
    end: float | None = Field(default=None, ge=0, le=86400)

    def settings(self):
        values = self.model_dump(exclude={'source', 'frame'})
        return CannySettings(**values)


def create_app(config, registry, root: Path, *, token=None, executor=None):
    executor = executor or LocalProcessExecutor(config.python, root/'src/worker.py', config.environment)
    lock = DirectoryLock(config.data_dir)

    @asynccontextmanager
    async def lifespan(app):
        lock.acquire()
        try:
            app.state.assets = AssetStore(config.data_dir)
            app.state.resources = ResourcePolicy(config.data_dir, config.resources)
            app.state.jobs = JobService(config, registry, executor, app.state.resources)
            app.state.edge_jobs = EdgeJobs(config.data_dir, app.state.assets)
            app.state.edit_jobs = EditJobs(config.data_dir,app.state.assets,app.state.jobs)
            app.state.blender = BlenderBridge()
            app.state.input_watcher = InputWatcher(app.state.assets)
            app.state.progressive = ProgressiveStore(config.data_dir / 'jobs')
            await app.state.jobs.start()
            await app.state.input_watcher.start()
            try: yield
            finally:
                await app.state.input_watcher.close()
                await app.state.edit_jobs.close()
                await app.state.edge_jobs.close()
                await app.state.jobs.close()
        finally: lock.release()

    app = FastAPI(title='VFX Studio AI Desktop API', version='2.1.0', lifespan=lifespan,docs_url=None,redoc_url=None,
        description='Versioned local video engine API for custom applications. Upload assets, submit a job, poll its status and download the MP4.')

    @app.middleware('http')
    async def access(request: Request, call_next):
        if request.url.path.startswith('/director'):
            return JSONResponse({'detail': 'Режиссёрский раздел удалён.'}, status_code=404)
        if not token and request.url.hostname not in ('127.0.0.1', 'localhost', '::1'):
            return JSONResponse({'detail': 'Invalid local host'}, status_code=403)
        if request.url.path.startswith('/api/') and token:
            if not secrets.compare_digest(request.headers.get('authorization', ''), 'Bearer '+token):
                return JSONResponse({'detail': 'Authentication required'}, status_code=401)
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('origin')
            if origin and origin != f'{request.url.scheme}://{request.headers.get("host")}':
                return JSONResponse({'detail': 'Cross-origin request rejected'}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith('/api/v1/account'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(ValueError)
    async def bad_request(request, exc): return JSONResponse({'detail': str(exc)}, status_code=400)

    @app.exception_handler(KeyError)
    async def missing(request, exc): return JSONResponse({'detail': 'Not found'}, status_code=404)

    api = APIRouter(prefix='/api/v1')

    @api.get('/health')
    async def health(): return {'status': 'ok', 'api_version': 1}

    @api.get('/backends')
    async def backends(): return app.state.jobs.backends()

    @api.get('/resources')
    async def resources():
        return app.state.resources.status(app.state.jobs.active_job)

    @api.put('/resources')
    async def update_resources(request: ResourceRequest):
        app.state.resources.update(request.model_dump())
        return app.state.resources.status(app.state.jobs.active_job)

    @api.get('/integrations/blender')
    async def blender_state(): return app.state.blender.current()

    @api.post('/integrations/blender/sessions', status_code=201)
    async def blender_connect(request: BlenderSessionRequest):
        return app.state.blender.create(request.scene, request.frame_start, request.frame_end)

    @api.patch('/integrations/blender/sessions/{ident}')
    async def blender_update(ident: str, request: BlenderStateRequest):
        changes = request.model_dump(exclude_none=True, exclude={'asset_id'})
        asset = None
        if request.asset_id:
            asset = app.state.assets.items[request.asset_id]
            if asset['role'] not in ('source', 'mask', 'depth', 'edges', 'reference', 'end_frame', 'tracking'):
                raise ValueError('Этот материал нельзя подключить к генерации.')
        return app.state.blender.update(ident, changes, asset=asset)

    @api.post('/integrations/blender/sessions/{ident}/frame')
    async def blender_frame(ident: str, file: UploadFile = File(...), frame: int = Form(...),
                            kind: Literal['viewport','render'] = Form('viewport')):
        try:
            if ident not in app.state.blender.sessions: raise KeyError(ident)
            if not -1048574 <= frame <= 1048574: raise ValueError('Недопустимый номер кадра.')
            data = await file.read(MAX_PREVIEW_BYTES+1)
            if len(data) > MAX_PREVIEW_BYTES: raise HTTPException(413, 'Предпросмотр больше 2 МБ.')
            image = await asyncio.to_thread(validated_preview, data)
            return app.state.blender.set_frame(ident, image, frame, kind)
        finally: await file.close()

    @api.get('/integrations/blender/sessions/{ident}/preview')
    async def blender_preview(ident: str):
        return Response(app.state.blender.image(ident), media_type='image/jpeg',
                        headers={'Cache-Control':'no-store'})

    @api.get('/integrations/blender/addon')
    async def blender_addon():
        # Source checkout or packaged desktop: ZIP is beside the application.
        import sys
        candidates = [root/'dist/VFX_Studio_AI_Blender_Addon.zip',
                      Path(sys.executable).parent/'VFX_Studio_AI_Blender_Addon.zip']
        archive = next((path for path in candidates if path.is_file()), None)
        if archive is None: raise HTTPException(404, 'Архив плагина ещё не собран.')
        return FileResponse(archive, media_type='application/zip', filename='VFX_Studio_AI_Blender_Addon.zip')

    @api.post('/assets', status_code=201)
    async def upload(role: str = Form(...), file: UploadFile = File(...)):
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,31}', role): raise ValueError('Invalid asset role')
        suffix = Path(file.filename or '').suffix.lower()
        allowed = ('.json',) if role == 'tracking' else ('.png', '.jpg', '.jpeg', '.webp') if role in ('reference','end_frame') else ('.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v')
        if suffix not in allowed: raise ValueError('Неподдерживаемый формат файла.')
        ident = uuid.uuid4().hex
        store = app.state.assets
        # JSON attachments must not share the metadata sidecar's ID.json name.
        path = store.folder / (ident+('.tracking.json' if role == 'tracking' else suffix))
        try:
            size = 0
            with path.open('wb') as stream:
                while chunk := await file.read(1024*1024):
                    size += len(chunk)
                    if size > (MAX_TRACKING_BYTES if role == 'tracking' else 2*1024**3):
                        raise HTTPException(413, 'Трекинг должен быть меньше 20 МБ.' if role == 'tracking' else 'Один файл должен быть меньше 2 ГБ.')
                    stream.write(chunk)
            item = await asyncio.to_thread(store.inspect, ident, path, Path(file.filename).name, role)
            store.add(item)
            return {k: v for k, v in item.items() if k != 'path'}
        except BaseException:
            path.unlink(missing_ok=True)
            (store.folder / (ident+'.thumb.jpg')).unlink(missing_ok=True)
            raise
        finally: await file.close()

    @api.get('/assets/{ident}/metadata')
    async def metadata(ident: str):
        return {k: v for k, v in app.state.assets.items[ident].items() if k != 'path'}

    @api.get('/assets/{ident}/thumbnail')
    async def thumbnail(ident: str):
        if app.state.assets.items[ident]['role'] == 'tracking': raise KeyError(ident)
        return FileResponse(app.state.assets.folder / (ident+'.thumb.jpg'))

    @api.get('/assets/{ident}')
    async def asset(ident: str): return FileResponse(app.state.assets.items[ident]['path'])

    @api.post('/jobs', status_code=202)
    async def submit(request: JobRequest, idempotency_key: str | None = Header(default=None,alias='Idempotency-Key',
            description='Optional stable key, 8..128 safe characters. Identical retries reuse the same job.')):
        from desktop_contract import idempotent_job
        existing, provenance=idempotent_job(app.state.jobs,idempotency_key,request.model_dump())
        if existing is not None:
            return existing
        spec = request.model_dump()
        from core.resolution import normalize
        backend = config.backends.get(spec.get('backend') or config.default_backend)
        if backend is None: raise ValueError('Unknown backend')
        spec = normalize(spec, registry.get(backend['provider']).describe(), metadata=app.state.assets.items)
        paths = app.state.assets.resolve(spec)
        return app.state.jobs.submit(spec, paths,provenance=provenance)

    def watched_spec(request):
        spec = request.model_dump()
        from core.resolution import normalize
        backend_id = spec.get('backend') or config.default_backend
        backend = config.backends.get(backend_id)
        if backend is None:
            raise ValueError('Unknown backend')
        plugin = registry.get(backend['provider'])
        spec = normalize(spec, plugin.describe(), metadata=app.state.assets.items)
        app.state.assets.resolve(spec)  # Validate IDs/roles; never accept client paths.
        spec['backend'] = backend_id
        model = {'backend': backend_id, 'provider': backend['provider'],
                 'fingerprint': plugin.status(backend['config']).get('fingerprint')}
        return spec, model

    @api.post('/input-watches', status_code=201)
    async def watch_inputs(request: JobRequest):
        spec, model = watched_spec(request)
        return await asyncio.to_thread(app.state.input_watcher.create, spec, model_identity=model)

    @api.put('/input-watches/{ident}')
    async def update_input_watch(ident: str, request: JobRequest):
        # Edits create a coherent revision. An active job and its solver history
        # remain immutable; submit a new job to render the revised scene.
        spec, model = watched_spec(request)
        return await asyncio.to_thread(app.state.input_watcher.update, ident, spec, model_identity=model)

    @api.get('/input-watches/{ident}')
    async def input_watch(ident: str):
        return app.state.input_watcher.get(ident)

    @api.delete('/input-watches/{ident}', status_code=204)
    async def remove_input_watch(ident: str):
        app.state.input_watcher.remove(ident)
        return Response(status_code=204)

    @api.post('/edit-info')
    async def edit_info(request: EditInput):
        _,info=app.state.edit_jobs.source(request.source,request.generation)
        return info

    @api.post('/edit-jobs',status_code=202)
    async def edit_submit(request: EditRequest):
        return app.state.edit_jobs.submit(request.source,request.generation,request.settings)

    @api.post('/timeline-edit-jobs',status_code=202)
    async def timeline_edit(request: TimelineEditInput):
        from core.nle import TimelineEdit,TimelineClip
        from core.render_timeline import clip_preview
        clips = []
        for item in request.clips:
            if item.ordinal is not None:
                if item.source or not item.generation: raise ValueError('Для готовой части укажите generation и ordinal.')
                app.state.jobs.get(item.generation)
                path = await asyncio.to_thread(clip_preview,app.state.progressive.reader(item.generation),item.ordinal)
            else:
                path,_ = app.state.edit_jobs.source(item.source,item.generation)
            clips.append(TimelineClip(str(path),item.start,item.in_point,item.out_point,
                                      item.track,item.volume,item.mute))
        settings = TimelineEdit(tuple(clips),request.width,request.height,request.fps,request.crf)
        return app.state.edit_jobs.submit_timeline(settings)

    @api.get('/edit-jobs')
    async def edit_list():
        return sorted(app.state.edit_jobs.jobs.values(),key=lambda job:job['created'],reverse=True)[:30]

    @api.get('/edit-jobs/{ident}')
    async def edit_job(ident: str): return app.state.edit_jobs.jobs[ident]

    @api.post('/edit-jobs/{ident}/cancel')
    async def edit_cancel(ident: str): return app.state.edit_jobs.cancel(ident)

    @api.post('/edge-preview')
    async def edge_preview(request: EdgeRequest):
        path, _ = app.state.edge_jobs.source(request.source)
        return await asyncio.to_thread(edge_preview_image, path, request.settings(), request.frame)

    @api.post('/edge-jobs', status_code=202)
    async def edge_submit(request: EdgeRequest):
        return app.state.edge_jobs.submit(request.source, request.settings())

    @api.get('/edge-jobs/{ident}')
    async def edge_job(ident: str):
        job = app.state.edge_jobs.jobs.get(ident)
        if job is None: raise KeyError(ident)
        return job

    @api.post('/edge-jobs/{ident}/cancel')
    async def edge_cancel(ident: str):
        if ident not in app.state.edge_jobs.jobs: raise KeyError(ident)
        return app.state.edge_jobs.cancel(ident)

    @api.get('/jobs')
    async def jobs(): return app.state.jobs.list()

    @api.get('/integrations/blender/result')
    async def blender_result():
        completed = [job for job in app.state.jobs.list() if job['status'] == 'completed']
        if not completed:
            raise HTTPException(404, 'Нет завершённой генерации для таймлайна Blender.')
        job = max(completed, key=lambda item: item.get('created', 0))
        return {'id': job['id'], 'fps': job['settings']['fps'],
                'url': '/api/v1/jobs/'+job['id']+'/result'}

    @api.get('/jobs/{ident}')
    async def job(ident: str): return app.state.jobs.get(ident)

    @api.get('/jobs/{ident}/benchmarks/total/{attempt}')
    async def benchmark_total(ident: str, attempt: int):
        try: path = app.state.jobs.benchmark_total_path(ident, attempt)
        except FileNotFoundError as exc: raise HTTPException(404, str(exc)) from exc
        return FileResponse(path, media_type='application/json',
                            headers={'Cache-Control': 'no-store'})

    @api.get('/jobs/{ident}/benchmarks/{window}')
    async def benchmark_window(ident: str, window: int):
        try: path = app.state.jobs.benchmark_path(ident, window)
        except FileNotFoundError as exc: raise HTTPException(404, str(exc)) from exc
        return FileResponse(path, media_type='application/json',
                            headers={'Cache-Control': 'no-store'})

    @api.post('/jobs/{ident}/cancel')
    async def cancel(ident: str): return app.state.jobs.cancel(ident)

    @api.post('/jobs/{ident}/resume', status_code=202)
    async def resume(ident: str):
        if app.state.jobs.get(ident)['status'] not in ('failed', 'cancelled'):
            raise HTTPException(409, 'Продолжить можно только остановленную задачу.')
        return app.state.jobs.resume(ident)

    @api.get('/jobs/{ident}/progressive')
    async def progressive(ident: str):
        job = app.state.jobs.get(ident)
        state = await asyncio.to_thread(app.state.progressive.reader(ident).status)
        state['job_status'] = job['status']
        state['frame_url_template'] = f'/api/v1/jobs/{ident}/frames/{{index}}'
        state['latest_frame_url'] = (f'/api/v1/jobs/{ident}/frames/{state["latest_frame"]}'
                                     if state['latest_frame'] is not None else None)
        return JSONResponse(state, headers={'Cache-Control': 'no-store'})

    @api.get('/jobs/{ident}/timeline')
    async def render_timeline(ident: str):
        from core.render_timeline import timeline_status
        job = app.state.jobs.get(ident)
        state = await asyncio.to_thread(timeline_status,job,app.state.progressive.reader(ident))
        return JSONResponse(state,headers={'Cache-Control':'no-store'})

    @api.get('/jobs/{ident}/clips/{ordinal}')
    async def render_clip(ident: str, ordinal: int):
        from core.render_timeline import clip_preview
        app.state.jobs.get(ident)
        path = await asyncio.to_thread(clip_preview,app.state.progressive.reader(ident),ordinal)
        return FileResponse(path,media_type='video/mp4')

    @api.get('/jobs/{ident}/frames/{index}')
    async def progressive_frame(ident: str, index: int):
        app.state.jobs.get(ident)  # Authorize an existing managed job first.
        def read_png():
            frame = app.state.progressive.reader(ident).frame(index)
            return frame_png(frame)
        data = await asyncio.to_thread(read_png)
        # Content comes from committed lossless RGB and never changes for this
        # immutable job/index. No unfinished latent step is exposed as a frame.
        return Response(data, media_type='image/png', headers={'Cache-Control': 'no-store'})

    @api.get('/jobs/{ident}/result')
    async def result(ident: str):
        job = app.state.jobs.get(ident)
        if job['status'] != 'completed': raise HTTPException(409, 'Видео ещё не готово')
        path = config.data_dir / 'jobs' / ident / 'result.mp4'
        if not path.is_file(): raise HTTPException(410, 'Файл результата удалён')
        return FileResponse(path, media_type='video/mp4', filename='vfx-'+ident[:8]+'.mp4')

    from desktop_contract import register_desktop_contract
    register_desktop_contract(app,api,config,root,token=token)
    if not token:
        from desktop_account import account_router
        app.include_router(account_router(root))
    app.include_router(api)
    app.mount('/', StaticFiles(directory=root/'web', html=True), name='studio')
    return app

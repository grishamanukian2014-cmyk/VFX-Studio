"""Readable, versioned desktop HTTP contract without changing engine behavior."""
import hashlib
import json
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class APIProblem(HTTPException):
    def __init__(self, status, code, message, headers=None):
        super().__init__(status, detail=message, headers=headers)
        self.code = code


def problem_response(status, code, message, *, detail=None, headers=None):
    return JSONResponse({'detail': message if detail is None else detail,
        'error': {'code':code, 'message':message}}, status_code=status, headers=headers)


def idempotent_job(jobs, key, spec):
    """The local engine is a single HTTP writer; no await splits submit/bind.

    The marker is persisted in the job's existing provenance, not a volatile
    process dictionary. It therefore survives a desktop restart.
    """
    if key is None:
        return None, None
    import re
    if not re.fullmatch(r'[A-Za-z0-9._:-]{8,128}', key):
        raise APIProblem(400, 'invalid_idempotency_key', 'Idempotency-Key must contain 8..128 safe characters')
    digest=hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',',':'),allow_nan=False).encode()).hexdigest()
    for job in jobs._jobs.values():
        marker=job.get('provenance',{}).get('desktop_request')
        if marker and marker.get('key') == key:
            if marker.get('sha256') != digest:
                raise APIProblem(409, 'idempotency_conflict', 'This Idempotency-Key belongs to another request')
            return jobs.get(job['id']), None
    return None, {'desktop_request':{'key':key,'sha256':digest}}


def register_desktop_contract(app, api, config, root, *, token=None):
    from core.jobs import QueueFullError

    @app.exception_handler(StarletteHTTPException)
    async def http_problem(request, exc):
        codes={400:'invalid_request',401:'authentication_required',402:'license_required',
            403:'access_denied',404:'not_found',409:'conflict',410:'result_removed',413:'file_too_large',429:'queue_full'}
        message=exc.detail if isinstance(exc.detail,str) else 'HTTP request failed'
        return problem_response(exc.status_code, getattr(exc,'code',codes.get(exc.status_code,'http_error')),
            message,detail=exc.detail,headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_problem(request, exc):
        return problem_response(422,'validation_error','Check the request fields',detail=jsonable_encoder(exc.errors()))

    @app.exception_handler(ValueError)
    async def invalid_problem(request, exc):
        if isinstance(exc,QueueFullError):
            return problem_response(429,'queue_full',str(exc),headers={'Retry-After':'3'})
        return problem_response(400,'invalid_request',str(exc))

    @app.exception_handler(KeyError)
    async def missing_problem(request, exc):
        return problem_response(404,'not_found','Not found')

    @api.get('/info', tags=['Connection'], summary='Connection settings and API capabilities')
    async def info():
        manager=getattr(app.state,'desktop_license',None)
        return {'product':'VFX Studio AI','product_version':'2.1.0','api_version':1,
            'base_path':'/api/v1','auth':{'scheme':'bearer' if token else 'loopback','token_required':bool(token)},
            'license':{'required':manager is not None,'active':bool(manager.status()['active']) if manager else True},
            'links':{'docs':'/api-docs','openapi':'/openapi.json','queue':'/api/v1/queue','jobs':'/api/v1/jobs'},
            'capabilities':{'managed_uploads':True,'async_jobs':True,'cancellation':True,'resume':True,
                'idempotency_header':'Idempotency-Key','source_resolution':'automatic'}}

    @api.get('/queue', tags=['Generation'], summary='Process slots and waiting generation jobs')
    async def queue():
        return app.state.jobs.queue_status()

    @app.get('/api-docs', include_in_schema=False)
    async def readable_docs():
        return FileResponse(root/'web/api-docs.html',media_type='text/html')

    @app.get('/docs', include_in_schema=False)
    async def docs_alias():
        return RedirectResponse('/api-docs')

    descriptions={
        ('/api/v1/health','GET'):('Connection','Check that the engine is running','Does not load model weights.'),
        ('/api/v1/backends','GET'):('Connection','List available AI backends','Read ready and runtime_ready before generating.'),
        ('/api/v1/assets','POST'):('Assets','Upload a video or reference image','Multipart form: role + file. Use returned id in generation inputs; local paths are never accepted.'),
        ('/api/v1/jobs','POST'):('Generation','Create a video generation job','Returns HTTP 202 immediately after admission. Poll the returned id. Optional Idempotency-Key prevents duplicate jobs.'),
        ('/api/v1/jobs','GET'):('Generation','List generation history','Newest jobs first.'),
        ('/api/v1/jobs/{ident}','GET'):('Generation','Read generation state and progress','Statuses: queued, running, completed, failed, cancelled. Progress may be null during loading.'),
        ('/api/v1/jobs/{ident}/cancel','POST'):('Generation','Cancel one waiting or running job','Does not cancel other jobs.'),
        ('/api/v1/jobs/{ident}/resume','POST'):('Generation','Resume a failed or cancelled job','Existing saved inputs and checkpoints are validated before execution.'),
        ('/api/v1/jobs/{ident}/result','GET'):('Generation','Download the completed MP4','Returns 409 while unfinished and 410 when the result file was removed.'),
    }
    for route in api.routes:
        for method in getattr(route,'methods',()):
            entry=descriptions.get((route.path,method))
            if entry:
                tag,summary,description=entry
                route.tags=[tag];route.summary=summary;route.description=description
    app.openapi_tags=[{'name':'Connection','description':'Connect and inspect available backends.'},
        {'name':'Assets','description':'Import files once, then reuse their managed IDs.'},
        {'name':'Generation','description':'Submit, observe, cancel, resume and download asynchronous jobs.'}]
    original_openapi=app.openapi
    def openapi():
        schema=original_openapi()
        scheme={'type':'http','scheme':'bearer','description':'VFX_API_TOKEN, when configured for this instance.'}
        schema.setdefault('components',{}).setdefault('securitySchemes',{})['EngineToken']=scheme
        if token:
            schema['security']=[{'EngineToken':[]}]
        definitions=schema['components'].setdefault('schemas',{})
        definitions['DesktopJob']={'type':'object','required':['id','status','stage'],
            'properties':{'id':{'type':'string','pattern':'^[0-9a-f]{32}$'},
                'status':{'type':'string','enum':['queued','running','completed','failed','cancelled']},
                'stage':{'type':'string'},'progress':{'type':['number','null'],'minimum':0,'maximum':1},
                'seed':{'type':'integer'},'error':{'type':['string','null']},'result_url':{'type':['string','null']},
                'queue_position':{'type':['integer','null']},'worker_id':{'type':['integer','null']}},
            'additionalProperties':True}
        definitions['DesktopAsset']={'type':'object','required':['id','role','name'],
            'properties':{'id':{'type':'string','pattern':'^[0-9a-f]{32}$'},'role':{'type':'string'},
                'name':{'type':'string'},'width':{'type':'integer'},'height':{'type':'integer'},
                'fps':{'type':'number'},'frames':{'type':'integer'},'duration':{'type':'number'}},'additionalProperties':True}
        for path,method,status,model in (('/api/v1/assets','post','201','DesktopAsset'),
                ('/api/v1/jobs','post','202','DesktopJob'),('/api/v1/jobs/{ident}','get','200','DesktopJob'),
                ('/api/v1/jobs/{ident}/cancel','post','200','DesktopJob'),
                ('/api/v1/jobs/{ident}/resume','post','202','DesktopJob')):
            schema['paths'][path][method]['responses'][status]['content']={'application/json':{'schema':{'$ref':'#/components/schemas/'+model}}}
        schema['paths']['/api/v1/jobs']['get']['responses']['200']['content']={'application/json':{'schema':{
            'type':'array','items':{'$ref':'#/components/schemas/DesktopJob'}}}}
        schema['paths']['/api/v1/jobs/{ident}/result']['get']['responses']['200']['content']={
            'video/mp4':{'schema':{'type':'string','format':'binary'}}}
        return schema
    app.openapi=openapi

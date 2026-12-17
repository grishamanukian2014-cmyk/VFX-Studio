"""Bounded preparation of real managed media chosen by the director planner.

This module never calls an LLM, loads a generator or executes arbitrary code.
Preparation steps are validated in full before any CPU job is submitted. The
application owns the immutable world revision and shields this whole operation
while its Ollama/generator resource lease is held.
"""
import asyncio
from copy import deepcopy
from dataclasses import asdict
import math
import re

from .compiler import PlanValidationError

MAX_STEPS = 3
_ID = re.compile(r'^[0-9a-f]{32}$')
_ALIAS = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
_CANNY_INTS = {'blur','aperture','brightness','thickness','close_gaps','long_side'}
_CANNY_BOOLS = {'l2','clahe','invert'}
_EDIT_INTS = {'long_side','rotation','crop_left','crop_top','crop_right','crop_bottom','crf'}
_EDIT_BOOLS = {'flip'}
_EDIT_ALLOWED = {'start','end','speed','long_side','fps','rotation','flip',
                 'crop_left','crop_top','crop_right','crop_bottom','crf'}
_SCENE_ALLOWED = {'camera_id','frame','end_frame','contour_ids','line_width'}


class PreparationFailed(PlanValidationError):
    def __init__(self, message, trace):
        self.trace = deepcopy(trace)
        super().__init__(message,code='preparation_failed',issues=self.trace)


def _invalid(message):
    raise PlanValidationError(message,code='invalid_preparation')


def _items(assets):
    # AssetStore has an .items dictionary; Mapping.items is a method.
    value = getattr(assets,'items',None)
    return value if isinstance(value,dict) else assets


def _shot(document,shot_id):
    shot = next((value for value in document.get('shots',[]) if value['id']==shot_id),None)
    if shot is None: raise KeyError(shot_id)
    return shot


def _has_bound_companions(document,shot):
    inputs = shot.get('inputs',{})
    selected = set(shot.get('entity_ids',[]))
    return bool(inputs.get('mask') or inputs.get('end_frame') or inputs.get('references') or
                any(value.get('reference_ids') for value in document.get('entities',[]) if value['id'] in selected))


def _edges_disabled(shot):
    return any(value['mode']=='off' and value['kind'] in ('edges','shape') and not value.get('target_id')
               for value in shot.get('constraints',[]))


def _video_info(item):
    if not isinstance(item,dict): _invalid('Preparation source must be a managed video.')
    for field in ('width','height','frames'):
        if type(item.get(field)) is not int or item[field]<1:
            _invalid('Preparation source has invalid video metadata: '+field)
    fps = item.get('fps')
    if isinstance(fps,bool) or not isinstance(fps,(int,float)) or not math.isfinite(fps) or fps<=0:
        _invalid('Preparation source has invalid FPS.')
    return {name:item[name] for name in ('width','height','frames','fps')} | {'duration':item['frames']/fps}


def _typed_settings(settings,allowed,integers,booleans):
    if not isinstance(settings,dict) or set(settings)-allowed:
        _invalid('Unknown or invalid preparation settings.')
    result = deepcopy(settings)
    for name,value in result.items():
        if name in integers:
            valid = type(value) is int
        elif name in booleans:
            valid = type(value) is bool
        elif name=='end' and value is None:
            valid = True
        else:
            valid = not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
        if not valid: _invalid('Invalid typed preparation setting: '+name)
    return result


def _scene_settings(settings,document,shot):
    if not isinstance(settings,dict) or set(settings)-_SCENE_ALLOWED:
        _invalid('Unknown 3D contour settings.')
    scene = document.get('scene')
    if not isinstance(scene,dict): _invalid('3D contours require an imported scene manifest.')
    from scene_geometry import validate_manifest,camera_at,matrix_at
    try: scene = validate_manifest(scene)
    except ValueError as error: _invalid(str(error))
    cameras = {camera['id'] for camera in scene.get('cameras',[])}
    camera = settings.get('camera_id') or shot.get('camera_id')
    if camera not in cameras: _invalid('Select a known camera from the imported 3D scene.')
    if shot.get('camera_id') and camera!=shot['camera_id']:
        _invalid('Preparation cannot replace the director-selected scene camera.')
    frame = settings.get('frame',shot.get('scene_frame'))
    if frame is None: frame = scene['frame_start']
    end = settings.get('end_frame',frame)
    width = settings.get('line_width',1)
    if any(type(value) is not int for value in (frame,end,width)):
        _invalid('3D contour frame/range/line width must be integers.')
    if shot.get('scene_frame') is not None and frame!=shot['scene_frame']:
        _invalid('Preparation cannot replace the director-selected scene frame.')
    if not scene['frame_start']<=frame<=end<=scene['frame_end'] or end-frame+1>81:
        _invalid('3D contour export must remain in the imported scene range and contain1..81 frames.')
    if not 1<=width<=9: _invalid('3D contour line width must be1..9.')
    selected = settings.get('contour_ids')
    known = {value['id'] for value in scene.get('contours',[])}
    if selected is not None:
        if (not isinstance(selected,list) or not selected or len(selected)>1024 or
                any(not isinstance(value,str) or value not in known for value in selected) or
                len(set(selected))!=len(selected)):
            _invalid('Preparation must select known unique 3D contour IDs.')
    elif not known: _invalid('The imported 3D scene contains no bound contours.')
    canonical = {'camera_id':camera,'frame':frame,'end_frame':end,'line_width':width}
    if selected is not None: canonical['contour_ids'] = deepcopy(selected)
    camera_info = next(value for value in scene['cameras'] if value['id']==camera)
    if max(camera_info['width'],camera_info['height'])>1024 or camera_info['width']*camera_info['height']>1_048_576:
        _invalid('CPU contour preparation supports at most1024 px per side and one megapixel.')
    try:
        for index in range(frame,end+1):
            camera_at(camera_info,index)
            for obj in scene['objects']: matrix_at(obj,index)
    except ValueError as error: _invalid(str(error))
    fps = scene['fps_num']/scene['fps_den']
    info = {'width':camera_info['width'],'height':camera_info['height'],'frames':end-frame+1,
            'fps':fps,'duration':(end-frame+1)/fps}
    return canonical,info


def validate_preparations(steps,document,shot_id,assets):
    """Validate a sequential DAG; returns canonical steps without performing work.

Only the selected shot's existing source/control IDs or earlier step outputs
are accessible. Metadata projections below are admission checks, not generated
assets; the runner uses and verifies the actual returned AssetStore entry.
"""
    from core.edges import CannySettings,geometry
    from core.video_editor import EditSettings
    if not isinstance(steps,list) or len(steps)>MAX_STEPS:
        _invalid('A preparation plan must contain at most three steps.')
    shot = _shot(document,shot_id)
    inputs = shot.get('inputs',{})
    imported = {value for value in (inputs.get('source'),*inputs.get('controls',{}).values()) if value}
    metadata = _items(assets)
    if not isinstance(metadata,dict): _invalid('Managed preparation assets are unavailable.')
    outputs,canonical = {},[]
    for step in steps:
        if not isinstance(step,dict) or set(step)-{'id','tool','source','settings','reason'}:
            _invalid('Preparation step has unknown fields.')
        ident,tool = step.get('id'),step.get('tool')
        if not isinstance(ident,str) or not _ALIAS.fullmatch(ident) or ident in outputs:
            _invalid('Preparation step ID must be a unique lower-case alias.')
        if tool not in ('canny.video','ffmpeg.edit','scene.contours'):
            _invalid('The requested preparation tool is not registered.')
        if tool in ('canny.video','scene.contours') and _edges_disabled(shot):
            _invalid('Contour preparation was disabled by the director.')
        reason = step.get('reason','')
        if not isinstance(reason,str) or len(reason)>2000:
            _invalid('Preparation reason must be a string of at most2000 characters.')
        result = {'id':ident,'tool':tool,'settings':{},'reason':reason}
        if tool=='scene.contours':
            if step.get('source') is not None: _invalid('3D contours use the immutable scene, not a file path/source.')
            settings,info = _scene_settings(step.get('settings',{}),document,shot)
            result['settings'] = settings
            outputs[ident] = {'role':'edges',**info}
        else:
            source = step.get('source')
            if not isinstance(source,str): _invalid('A preparation source ID is required.')
            if source.startswith('step:'):
                previous = source[5:]
                if previous not in outputs: _invalid('Preparation can only use an earlier step output.')
                item = outputs[previous]
            else:
                if not _ID.fullmatch(source) or source not in imported:
                    _invalid('Preparation source must belong to the selected shot.')
                item = metadata.get(source)
                if not item: _invalid('Preparation source is missing from managed materials.')
            info = _video_info(item)
            if item.get('role') not in ('source','depth','edges','pose','flow','scribble','grayscale'):
                _invalid('Preparation source role is not a supported input video.')
            result['source'] = source
            try:
                if tool=='canny.video':
                    settings = _typed_settings(step.get('settings',{}),set(CannySettings.__dataclass_fields__),
                                               _CANNY_INTS,_CANNY_BOOLS)
                    model = CannySettings(**settings); model.validate()
                    if model.start>=info['duration']: raise ValueError('Preparation starts beyond the video.')
                    _,_,width,height = geometry(info['width'],info['height'],model.long_side)
                    fps = model.fps or info['fps']
                    duration = min(model.end or info['duration'],info['duration'])-model.start
                    frames = max(1,math.ceil(duration*fps-1e-8))
                    if frames>100000: raise ValueError('Canny preparation exceeds100000 frames.')
                    outputs[ident] = {'role':'edges','width':width,'height':height,'fps':fps,
                                      'frames':frames,'duration':frames/fps}
                    result['settings'] = asdict(model)
                else:
                    if item.get('role')!='source':
                        _invalid('FFmpeg preparation currently supports source footage only; control semantics must be preserved.')
                    if _has_bound_companions(document,shot):
                        _invalid('FFmpeg preparation would desynchronise bound masks/references/ending frames.')
                    settings = _typed_settings(step.get('settings',{}),_EDIT_ALLOWED,_EDIT_INTS,_EDIT_BOOLS)
                    model = EditSettings(**settings); model.validate(info)
                    width = info['width']-model.crop_left-model.crop_right
                    height = info['height']-model.crop_top-model.crop_bottom
                    if model.rotation in (90,270): width,height = height,width
                    if model.long_side:
                        scale = min(1,model.long_side/max(width,height))
                        width,height = max(2,round(width*scale)),max(2,round(height*scale))
                    width,height = width+width%2,height+height%2
                    fps,duration = model.fps or info['fps'],model.duration(info)
                    frames = max(1,math.ceil(duration*fps-1e-8))
                    outputs[ident] = {'role':'source','width':width,'height':height,'fps':fps,
                                      'frames':frames,'duration':frames/fps}
                    result['settings'] = {name:value for name,value in asdict(model).items() if name in _EDIT_ALLOWED}
            except (ValueError,TypeError,OverflowError) as error:
                if isinstance(error,PlanValidationError): raise
                _invalid(str(error))
        canonical.append(result)
    return canonical


async def _wait_owned(task,cancel=None):
    """Cancellation cannot abandon an actual CPU thread/FFmpeg subprocess."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if cancel is not None: cancel()
        while not task.done():
            try: await asyncio.shield(task)
            except asyncio.CancelledError: continue
            except BaseException: break
        # Retrieve exceptions from a finished task before propagating the
        # caller's cancellation. CPU callbacks may fail while cleaning up.
        if not task.cancelled(): task.exception()
        raise


async def run_preparations(steps,*,document,shot_id,assets,edge_jobs,edit_jobs,contour_export):
    """Run validated real services and return only verified managed outputs.

The injected contour exporter receives the immutable scene and typed settings;
the host supplies its actual CPU/FFmpeg implementation. No world mutation or
generation submission occurs here.
"""
    from core.edges import CannySettings
    from core.video_editor import EditSettings
    canonical = validate_preparations(steps,document,shot_id,assets)
    outputs,trace,dependencies = {},[],set()
    metadata = _items(assets)
    for step in canonical:
        tool,settings = step['tool'],step['settings']
        source = step.get('source')
        if source and source.startswith('step:'): source = outputs[source[5:]]['id']
        elif source: dependencies.add(source)
        entry = {'id':step['id'],'tool':tool,'settings':deepcopy(settings),
                 'reason':step['reason'],'status':'running'}
        if source: entry['source_id'] = source
        trace.append(entry)
        try:
            if tool=='scene.contours':
                if not callable(contour_export): raise ValueError('Actual3D contour export is unavailable.')
                task = asyncio.create_task(contour_export(document['scene'],**settings))
                asset = await _wait_owned(task)
            else:
                service = edge_jobs if tool=='canny.video' else edit_jobs
                if service is None: raise ValueError('Actual CPU preparation service is unavailable: '+tool)
                job = (service.submit(source,CannySettings(**settings)) if tool=='canny.video' else
                       service.submit(source,None,EditSettings(**settings)))
                ident = job['id']; entry['job_id'] = ident
                task = service.task
                if not isinstance(task,asyncio.Task): raise ValueError('Preparation service did not start a real task.')
                await _wait_owned(task,lambda:service.cancel(ident))
                final = service.jobs[ident]
                if final['status']!='completed':
                    raise ValueError(final.get('error') or 'Preparation did not complete: '+final['status'])
                asset = final.get('asset')
            role = 'source' if tool=='ffmpeg.edit' else 'edges'
            if not isinstance(asset,dict) or not _ID.fullmatch(str(asset.get('id',''))):
                raise ValueError('Preparation returned no valid managed asset.')
            stored = metadata.get(asset['id'])
            if not stored or stored.get('role')!=role or asset.get('role')!=role:
                raise ValueError('Preparation output is not registered with its expected role.')
            _video_info(stored)
            public = {name:deepcopy(value) for name,value in stored.items() if name!='path'}
            outputs[step['id']] = public
            entry.update(status='completed',asset_id=public['id'],role=role)
        except asyncio.CancelledError:
            entry['status'] = 'cancelled'
            raise
        except Exception as error:
            entry.update(status='failed',error=str(error))
            raise PreparationFailed('Подготовка материала не завершена: '+str(error),trace) from error
    return {'outputs':outputs,'trace':trace,'dependency_ids':sorted(dependencies)}


def preparation_catalog(document=None,shot_id=None,assets=None):
    """Concise provider-neutral tool descriptions for the actual LLM context."""
    catalog = [
        {'id':'canny.video','output_role':'edges','source':'selected shot source/control UUID or step:<earlier id>',
         'description':'Real CPU OpenCV Canny. Produces contours, not depth or geometry.',
         'settings':{'low':'0..2040','high':'low..2040','blur':'0 or odd1..31','sigma':'0..10',
                     'aperture':'3|5|7','l2':'bool','contrast':'0.1..4','brightness':'integer -100..100',
                     'clahe':'bool','clahe_clip':'1..10','thickness':'integer1..9','close_gaps':'integer0..5',
                     'invert':'bool','long_side':'0 or64..3840','fps':'0 or1..120',
                     'start':'seconds >=0','end':'seconds >start or null'}},
        {'id':'ffmpeg.edit','output_role':'source','source':'selected source UUID or earlier source output',
         'description':'Real FFmpeg source edit; unavailable with bound masks/references/end frame. No audio edits.',
         'settings':{'start':'seconds >=0','end':'seconds >start or null','speed':'0.25..4',
                     'long_side':'0 or64..3840','fps':'0 or1..240','rotation':'0|90|180|270','flip':'bool',
                     'crop_left':'integer >=0','crop_top':'integer >=0','crop_right':'integer >=0',
                     'crop_bottom':'integer >=0','crf':'integer12..30'}},
        {'id':'scene.contours','output_role':'edges','source':None,
         'description':'Project existing object-bound3D curves using real scene geometry/camera; no reconstruction.',
         'settings':{'camera_id':'known scene camera UUID; preserve director selection','frame':'scene integer frame',
                     'end_frame':'scene integer >=frame; maximum81 frames',
                     'contour_ids':'optional list of known contour UUIDs','line_width':'integer1..9'}}
    ]
    if document is None: return catalog
    shot = _shot(document,shot_id)
    metadata = _items(assets)
    if not isinstance(metadata,dict): metadata = {}
    inputs = shot.get('inputs',{})
    videos = []
    for ident in (inputs.get('source'),*inputs.get('controls',{}).values()):
        item = metadata.get(ident)
        if not item or item.get('role') not in ('source','depth','edges','pose','flow','scribble','grayscale'): continue
        try: _video_info(item)
        except PlanValidationError: continue
        videos.append(item)
    enabled = set()
    if videos and not _edges_disabled(shot): enabled.add('canny.video')
    if (any(value.get('id')==inputs.get('source') and value.get('role')=='source' for value in videos)
            and not _has_bound_companions(document,shot)):
        enabled.add('ffmpeg.edit')
    scene = document.get('scene')
    if (isinstance(scene,dict) and scene.get('cameras') and scene.get('contours') and not _edges_disabled(shot)):
        enabled.add('scene.contours')
    return [value for value in catalog if value['id'] in enabled]

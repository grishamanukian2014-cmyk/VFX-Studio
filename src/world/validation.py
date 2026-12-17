"""Strict JSON contracts for author projects, separate from model requests.

Original prose is preserved. Only IDs and omitted schema defaults are generated;
this module never interprets a script or promotes AI assumptions to facts.
"""
import json
import math
import re
import uuid

MAX_DOCUMENT_BYTES = 2 * 1024**2
ID_PATTERN = re.compile(r'^[0-9a-f]{32}$')
CONTROL_PATTERN = re.compile(r'^[a-z][a-z0-9_]{0,63}$')


def validate_id(value, label='ID'):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f'{label} must be 32 lowercase hexadecimal characters')
    return value


def finite_json(value, *, max_bytes=MAX_DOCUMENT_BYTES):
    """Bound depth/size before serialization, return a detached JSON copy."""
    stack = [(value, 0)]
    nodes = 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if depth > 32 or nodes > 100_000:
            raise ValueError('JSON nesting or node limit exceeded')
        if isinstance(item, dict):
            if any(not isinstance(k, str) or len(k) > 256 for k in item):
                raise ValueError('JSON object keys must be strings of at most 256 characters')
            stack.extend((child, depth+1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth+1) for child in item)
        elif item is None or isinstance(item, (str, bool, int)):
            pass
        elif isinstance(item, float):
            if not math.isfinite(item): raise ValueError('JSON numbers must be finite')
        else:
            raise ValueError('Only JSON values are accepted')
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise ValueError('A finite UTF-8 JSON document is required') from error
    if len(encoded) > max_bytes:
        raise ValueError(f'JSON document exceeds {max_bytes} bytes')
    return json.loads(encoded)


def _object(value, allowed, label):
    if not isinstance(value, dict): raise ValueError(f'{label} must be an object')
    unknown = set(value)-set(allowed)
    if unknown: raise ValueError(f'Unknown {label} fields: '+', '.join(sorted(unknown)))
    return value


def _text(value, label, maximum, *, required=False):
    if not isinstance(value, str) or len(value) > maximum or (required and not value.strip()):
        raise ValueError(f'{label} must be '+('nonempty ' if required else '')+f'text of at most {maximum} characters')
    return value


def _integer(value, label):
    if type(value) is not int or not -(2**53-1) <= value <= 2**53-1:
        raise ValueError(f'{label} must be a safe JSON integer')
    return value


def _list(value, label, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f'{label} must be a list of at most {maximum} items')
    return value


def _id(value, label):
    return validate_id(value, label) if value is not None else uuid.uuid4().hex


def _optional_id(value, label):
    return None if value is None else validate_id(value, label)


def _unique(items, label):
    values = [item['id'] for item in items]
    if len(values) != len(set(values)): raise ValueError(f'Duplicate {label} ID')


def _input_ids(value):
    value = _object(value, ('source','mask','references','end_frame','controls'), 'shot inputs')
    result = {name:_optional_id(value.get(name),name+' asset ID') for name in ('source','mask','end_frame')}
    result['references'] = [validate_id(item,'reference asset ID') for item in
        _list(value.get('references',[]),'references',8)]
    if len(set(result['references'])) != len(result['references']):
        raise ValueError('Duplicate reference asset ID')
    controls = value.get('controls',{})
    if not isinstance(controls,dict) or len(controls)>16:
        raise ValueError('controls must be an object of at most 16 streams')
    if any(not CONTROL_PATTERN.fullmatch(kind) for kind in controls):
        raise ValueError('Invalid control kind')
    result['controls'] = {kind:validate_id(ident,kind+' asset ID') for kind,ident in controls.items()}
    return result


def normalize_document(document):
    """Normalize version 1; referenced assets are resolved by the application."""
    value = _object(finite_json(document), ('version','title','script','world_description','style',
                                          'entities','facts','shots','scene'), 'project')
    version = value.get('version',1)
    if type(version) is not int or version != 1: raise ValueError('Unsupported author project version')
    result = {'version':1,
        'title':_text(value.get('title',''),'title',256,required=True),
        'script':_text(value.get('script',''),'script',1_000_000),
        'world_description':_text(value.get('world_description',''),'world_description',500_000),
        'style':_text(value.get('style',''),'style',64_000)}
    entities = []
    for item in _list(value.get('entities',[]),'entities',512):
        item = _object(item,('id','name','kind','description','properties','reference_ids'),'entity')
        kind = item.get('kind','object')
        if kind not in ('character','object','location'): raise ValueError('Unsupported entity kind')
        properties = item.get('properties',{})
        if not isinstance(properties,dict) or len(properties)>256:
            raise ValueError('Entity properties must be an object of at most 256 entries')
        references = [validate_id(i,'reference asset ID') for i in
                      _list(item.get('reference_ids',[]),'entity reference_ids',8)]
        if len(references) != len(set(references)): raise ValueError('Duplicate entity reference asset ID')
        entities.append({'id':_id(item.get('id'),'entity ID'),
            'name':_text(item.get('name',''),'entity name',256,required=True),'kind':kind,
            'description':_text(item.get('description',''),'entity description',32_000),
            'properties':properties,'reference_ids':references})
    _unique(entities,'entity')
    entity_ids = {item['id'] for item in entities}
    result['entities'] = entities
    facts = []
    for item in _list(value.get('facts',[]),'facts',4096):
        item = _object(item,('id','entity_id','property','value','story_from','story_to','source','citation'),'fact')
        entity = _optional_id(item.get('entity_id'),'fact entity ID')
        if entity is not None and entity not in entity_ids: raise ValueError('Fact refers to an unknown entity')
        if 'value' not in item: raise ValueError('Fact requires a value')
        start, end = item.get('story_from'), item.get('story_to')
        if start is not None: _integer(start,'story_from')
        if end is not None: _integer(end,'story_to')
        if start is not None and end is not None and end<start: raise ValueError('Fact story range is reversed')
        source = item.get('source','director')
        if source not in ('director','analysis','assumption'): raise ValueError('Unsupported fact source')
        facts.append({'id':_id(item.get('id'),'fact ID'),'entity_id':entity,
            'property':_text(item.get('property',''),'fact property',256,required=True),'value':item['value'],
            'story_from':start,'story_to':end,'source':source,
            'citation':_text(item.get('citation',''),'fact citation',4000)})
    _unique(facts,'fact')
    result['facts'] = facts
    scene = value.get('scene')
    if scene is not None:
        from scene_geometry import validate_manifest
        scene = validate_manifest(scene)
        for record in scene.get('objects',[])+scene.get('cameras',[]):
            entity = record.get('entity_id')
            if entity is not None and entity not in entity_ids:
                raise ValueError('Scene refers to an unknown author entity')
    result['scene'] = scene
    camera_ids = {record['id'] for record in scene.get('cameras',[])} if scene else set()
    shots = []
    for item in _list(value.get('shots',[]),'shots',1024):
        item = _object(item,('id','title','story_time','brief','entity_ids','inputs','constraints',
                             'conditioning','camera_id','scene_frame'),'shot')
        members = [validate_id(i,'shot entity ID') for i in _list(item.get('entity_ids',[]),'shot entity_ids',512)]
        if len(members) != len(set(members)): raise ValueError('Duplicate shot entity ID')
        if set(members)-entity_ids: raise ValueError('Shot refers to an unknown entity')
        conditioning = item.get('conditioning','none')
        if conditioning not in ('none','source','depth','edges','auto'): raise ValueError('Unsupported conditioning selection')
        camera = _optional_id(item.get('camera_id'),'shot camera ID')
        frame = item.get('scene_frame')
        if camera is not None and camera not in camera_ids: raise ValueError('Shot refers to an unknown scene camera')
        if frame is not None:
            _integer(frame,'scene_frame')
            if not scene or not scene['frame_start']<=frame<=scene['frame_end']:
                raise ValueError('Shot frame is outside the imported scene')
        constraints = []
        for constraint in _list(item.get('constraints',[]),'constraints',128):
            constraint = _object(constraint,('id','kind','mode','target_id','description'),'constraint')
            kind, mode = constraint.get('kind'), constraint.get('mode','preferred')
            if kind not in ('depth','edges','source','shape','camera','appearance'): raise ValueError('Unsupported constraint kind')
            if mode not in ('off','preferred','required'): raise ValueError('Unsupported constraint mode')
            target = _optional_id(constraint.get('target_id'),'constraint target ID')
            if target is not None and target not in entity_ids: raise ValueError('Constraint refers to an unknown entity')
            constraints.append({'id':_id(constraint.get('id'),'constraint ID'),'kind':kind,'mode':mode,
                'target_id':target,'description':_text(constraint.get('description',''),'constraint description',4000)})
        _unique(constraints,'constraint')
        shots.append({'id':_id(item.get('id'),'shot ID'),
            'title':_text(item.get('title',''),'shot title',256),
            'story_time':_integer(item.get('story_time',0),'story_time'),
            'brief':_text(item.get('brief',''),'shot brief',32_000),
            'entity_ids':members,'inputs':_input_ids(item.get('inputs',{})),
            'constraints':constraints,'conditioning':conditioning,'camera_id':camera,'scene_frame':frame})
    _unique(shots,'shot')
    result['shots'] = shots
    return finite_json(result)

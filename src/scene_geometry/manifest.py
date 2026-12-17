"""Version-one interchange for small rigid meshes, cameras and local 3D curves.

Matrices are row-major arrays acting on column vectors. Camera view maps world
to camera; projection produces OpenGL homogeneous clip coordinates. Negative
camera Z points into a conventional perspective view. No automatic interpolation,
camera solving, deformation or guessed unit conversion is performed.
"""
import hashlib
import json
import math
import re

MAX_VERTICES = 16_384
MAX_TRIANGLES = 32_768
MAX_CURVE_POINTS = 16_384
_ID = re.compile(r'^[0-9a-f]{32}$')


def _fields(value, allowed, required=(), label='object'):
    if not isinstance(value, dict): raise ValueError(f'{label} must be an object')
    if any(not isinstance(name,str) for name in value): raise ValueError(f'{label} field names must be strings')
    unknown = set(value)-set(allowed)
    if unknown: raise ValueError(f'Unknown {label} fields: {sorted(unknown)}')
    if set(required)-set(value): raise ValueError(f'Missing {label} fields: {sorted(set(required)-set(value))}')


def _id(value, label):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f'{label} must be a stable 32-character lowercase hexadecimal ID')
    return value


def _integer(value, label, lo=-1_048_574, hi=1_048_574):
    if type(value) is not int or not lo <= value <= hi: raise ValueError(f'Invalid {label}')
    return value


def _number(value, label):
    if type(value) not in (int, float) or abs(value) > 1e12 or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite bounded number')
    return float(value)


def _list(value, label, maximum, minimum=0):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f'{label} must contain between {minimum} and {maximum} entries')
    return value


def _text(value, label):
    if not isinstance(value, str) or len(value) > 256: raise ValueError(f'Invalid {label}')
    return value


def _points(value, label, maximum, minimum):
    result = []
    for point in _list(value, label, maximum, minimum):
        if not isinstance(point, list) or len(point) != 3: raise ValueError(f'{label} needs XYZ triples')
        result.append([_number(x, label) for x in point])
    return result


def _matrix(value, label, affine=False):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f'{label} must be a row-major 4x4 matrix')
    result = []
    for row in value:
        if not isinstance(row, list) or len(row) != 4: raise ValueError(f'{label} must be a 4x4 matrix')
        result.append([_number(x, label) for x in row])
    if affine and any(abs(a-b) > 1e-9 for a,b in zip(result[3], [0,0,0,1])):
        raise ValueError(f'{label} must be affine with last row [0,0,0,1]')
    # Reject singular transforms/projections without importing a model or NumPy.
    reduced = [row[:] for row in result]
    for col in range(4):
        pivot = max(range(col,4), key=lambda i:abs(reduced[i][col]))
        if abs(reduced[pivot][col]) < 1e-12: raise ValueError(f'{label} is singular')
        reduced[col], reduced[pivot] = reduced[pivot], reduced[col]
        for row in range(col+1,4):
            ratio = reduced[row][col]/reduced[col][col]
            for j in range(col+1,4): reduced[row][j] -= ratio*reduced[col][j]
    return result


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def mesh_revision(vertices, triangles):
    return _digest({'vertices':[[float(x) for x in p] for p in vertices],'triangles':triangles})


def scene_key(scene):
    return _digest(scene)


def _samples(value, label, first, last, matrices):
    result = []
    previous = None
    for sample in _list(value, label, 4096, 1):
        _fields(sample, ['frame', *matrices], ['frame', *matrices], label)
        frame = _integer(sample['frame'], label+' frame',first,last)
        if previous is not None and frame <= previous: raise ValueError(f'{label} frames must increase without duplicates')
        previous = frame
        result.append(dict(frame=frame, **{name:_matrix(sample[name],label+' '+name,
            affine=name!='projection') for name in matrices}))
    return result


def validate_manifest(value):
    """Validate and normalize a bounded JSON-only scene; caller retains ownership.

    Returns a fresh value. Supplied mesh revisions must equal actual geometry;
    changed topology therefore cannot silently retain an old curve binding.
    """
    # A caller may use this independently of WorldStore's JSON size guard.
    # Bound the nested structure before normalization makes any copies.
    stack = [(value,0)]
    nodes = 0
    while stack:
        item,depth = stack.pop()
        nodes += 1
        if nodes > 100_000 or depth > 16: raise ValueError('Scene JSON structure budget exceeded')
        if isinstance(item,dict):
            if len(item)+nodes+len(stack)>100_000: raise ValueError('Scene JSON structure budget exceeded')
            stack.extend((v,depth+1) for v in item.values())
        elif isinstance(item,list):
            if len(item)+nodes+len(stack)>100_000: raise ValueError('Scene JSON structure budget exceeded')
            stack.extend((v,depth+1) for v in item)
        elif item is not None and type(item) not in (str,int,float,bool):
            raise ValueError('Scene must contain only JSON values')
    _fields(value, ['version','units','coordinate_system','matrix_convention','clip_space',
        'fps_num','fps_den','frame_start','frame_end','meshes','objects','cameras','contours'],
        ['version','units','coordinate_system','matrix_convention','clip_space',
         'fps_num','fps_den','frame_start','frame_end','meshes','objects','cameras'], 'scene')
    if type(value['version']) is not int or value['version'] != 1: raise ValueError('Unsupported scene geometry version')
    for name, expected in [('units','meters'),('coordinate_system','blender_z_up'),
                           ('matrix_convention','row_major_column_vector'),('clip_space','opengl')]:
        if value[name] != expected: raise ValueError(f'Unsupported scene {name}: expected {expected}')
    result = {name:value[name] for name in ('version','units','coordinate_system','matrix_convention','clip_space')}
    result['fps_num'] = _integer(value['fps_num'],'fps numerator',1,240_000)
    result['fps_den'] = _integer(value['fps_den'],'fps denominator',1,100_000)
    if not 0 < result['fps_num']/result['fps_den'] <= 240: raise ValueError('Scene FPS must be in (0,240]')
    first = result['frame_start'] = _integer(value['frame_start'],'frame_start')
    last = result['frame_end'] = _integer(value['frame_end'],'frame_end',first)
    result['meshes'], result['objects'], result['cameras'], result['contours'] = [], [], [], []
    meshes, objects, camera_ids, contour_ids = {}, {}, set(), set()
    vertex_count = triangle_count = curve_count = 0
    for mesh in _list(value['meshes'],'meshes',64):
        _fields(mesh,['id','vertices','triangles','revision'],['id','vertices','triangles'],'mesh')
        ident = _id(mesh['id'],'mesh id')
        if ident in meshes: raise ValueError('Duplicate mesh ID')
        vertices = _points(mesh['vertices'],'mesh vertices',MAX_VERTICES,3)
        triangles = []
        for tri in _list(mesh['triangles'],'mesh triangles',MAX_TRIANGLES,1):
            if not isinstance(tri,list) or len(tri)!=3 or any(type(i) is not int or not 0 <= i < len(vertices) for i in tri):
                raise ValueError('Triangle must contain three valid vertex indices')
            if len(set(tri)) != 3: raise ValueError('Degenerate triangle indices')
            a,b,c = [vertices[i] for i in tri]
            u,v = [b[i]-a[i] for i in range(3)],[c[i]-a[i] for i in range(3)]
            cross = [u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
            if sum(x*x for x in cross) < 1e-24: raise ValueError('Degenerate triangle geometry')
            triangles.append(tri[:])
        vertex_count += len(vertices); triangle_count += len(triangles)
        if vertex_count > MAX_VERTICES or triangle_count > MAX_TRIANGLES: raise ValueError('Scene geometry budget exceeded')
        revision = mesh_revision(vertices,triangles)
        if mesh.get('revision',revision) != revision: raise ValueError('Mesh revision does not match geometry content')
        normalized = dict(id=ident,vertices=vertices,triangles=triangles,revision=revision)
        meshes[ident] = normalized; result['meshes'].append(normalized)
    for obj in _list(value['objects'],'objects',64):
        _fields(obj,['id','name','entity_id','mesh_id','transform','transforms'],['id','mesh_id'],'object')
        ident = _id(obj['id'],'object id')
        if ident in objects: raise ValueError('Duplicate object ID')
        mesh_id = _id(obj['mesh_id'],'object mesh_id')
        if mesh_id not in meshes: raise ValueError('Object references an unknown mesh')
        if ('transform' in obj) == ('transforms' in obj): raise ValueError('Object needs one static transform or sampled transforms')
        normalized = dict(id=ident,name=_text(obj.get('name',''),'object name'),mesh_id=mesh_id)
        if obj.get('entity_id') is not None: normalized['entity_id'] = _id(obj['entity_id'],'object entity_id')
        if 'transform' in obj: normalized['transform'] = _matrix(obj['transform'],'object transform',affine=True)
        else: normalized['transforms'] = _samples(obj['transforms'],'object transforms',first,last,['matrix'])
        objects[ident] = normalized; result['objects'].append(normalized)
    for camera in _list(value['cameras'],'cameras',16):
        _fields(camera,['id','name','entity_id','width','height','view','projection','samples'],
                ['id','width','height'],'camera')
        ident = _id(camera['id'],'camera id')
        if ident in camera_ids: raise ValueError('Duplicate camera ID')
        camera_ids.add(ident)
        normalized = dict(id=ident,name=_text(camera.get('name',''),'camera name'),
            width=_integer(camera['width'],'camera width',1,8192),height=_integer(camera['height'],'camera height',1,8192))
        if camera.get('entity_id') is not None: normalized['entity_id'] = _id(camera['entity_id'],'camera entity_id')
        if 'samples' in camera:
            if 'view' in camera or 'projection' in camera: raise ValueError('Camera cannot mix static matrices and samples')
            normalized['samples'] = _samples(camera['samples'],'camera samples',first,last,['view','projection'])
        else:
            if 'view' not in camera or 'projection' not in camera: raise ValueError('Camera needs view and projection matrices or samples')
            normalized.update(view=_matrix(camera['view'],'camera view',affine=True),
                              projection=_matrix(camera['projection'],'camera projection'))
        result['cameras'].append(normalized)
    for contour in _list(value.get('contours',[]),'contours',512):
        _fields(contour,['id','object_id','mesh_revision','points','closed'],
                ['id','object_id','mesh_revision','points'],'contour binding')
        ident = _id(contour['id'],'contour id')
        if ident in contour_ids: raise ValueError('Duplicate contour ID')
        contour_ids.add(ident)
        object_id = _id(contour['object_id'],'contour object_id')
        if object_id not in objects: raise ValueError('Contour references an unknown object')
        if contour['mesh_revision'] != meshes[objects[object_id]['mesh_id']]['revision']:
            raise ValueError('Contour binding is stale: mesh revision changed')
        closed = contour.get('closed',False)
        if type(closed) is not bool: raise ValueError('Contour closed must be a boolean')
        points = _points(contour['points'],'contour points',4096,3 if closed else 2)
        curve_count += len(points)
        if curve_count > MAX_CURVE_POINTS: raise ValueError('Scene contour budget exceeded')
        result['contours'].append(dict(id=ident,object_id=object_id,mesh_revision=contour['mesh_revision'],
                                      points=points,closed=closed))
    return result


def matrix_at(obj, frame):
    if 'transform' in obj: return obj['transform']
    for item in obj['transforms']:
        if item['frame'] == frame: return item['matrix']
    raise ValueError(f'No exact object transform sample for frame {frame}; interpolation is unsupported')


def camera_at(camera, frame):
    if 'view' in camera: return camera['view'],camera['projection']
    for item in camera['samples']:
        if item['frame'] == frame: return item['view'],item['projection']
    raise ValueError(f'No exact camera sample for frame {frame}; interpolation is unsupported')

"""Bounded reference CPU renderer for object-local contour curves.

All mesh triangles populate an OpenGL normalized-depth z-buffer, including
objects without contour bindings. Curves are clipped and tested against it.
This is a small rigid-scene interchange renderer, not a Blender replacement.
"""
import math
from .manifest import validate_manifest, scene_key, matrix_at, camera_at, _digest
from .projection import multiply, transform, pixel, select

_PLANES = ((1,0,0,1),(-1,0,0,1),(0,1,0,1),(0,-1,0,1),(0,0,1,1),(0,0,-1,1))


def _distance(point,plane): return sum(a*b for a,b in zip(point,plane))


def _mix(a,b,t): return [a[i]+t*(b[i]-a[i]) for i in range(4)]


def _polygon(points):
    for plane in _PLANES:
        if not points: break
        output = []
        previous = points[-1]
        d0 = _distance(previous,plane)
        for current in points:
            d1 = _distance(current,plane)
            if (d0 >= 0) != (d1 >= 0): output.append(_mix(previous,current,d0/(d0-d1)))
            if d1 >= 0: output.append(current)
            previous,d0 = current,d1
        points = output
    return points


def _line(a,b):
    lower,upper = 0.0,1.0
    for plane in _PLANES:
        d0,d1 = _distance(a,plane),_distance(b,plane)
        if d0 < 0 and d1 < 0: return None
        if d0 < 0 or d1 < 0:
            t = d0/(d0-d1)
            if d0 < 0: lower = max(lower,t)
            else: upper = min(upper,t)
    if lower > upper: return None
    return _mix(a,b,lower),_mix(a,b,upper)


def render_contours(scene,camera_id,frame,*,contour_ids=None,line_width=1,depth_tolerance=.002,
                    max_work=20_000_000):
    """Return ``(Frame(mode='L'), provenance)`` with actual CPU visibility.

    Depth tolerance is normalized clip-depth, not a metric distance. The
    one-megapixel/1024-side tool limit is explicit and does not limit storage or
    the AI generator. Sampled transforms/cameras require exact frame coverage.
    """
    import numpy as np
    from core.model_adapter import Frame
    scene = validate_manifest(scene)
    objects,camera,vp = select(scene,None,camera_id,frame)
    width,height = camera['width'],camera['height']
    if max(width,height)>1024 or width*height>1_048_576: raise ValueError('CPU contour renderer supports at most 1024 px per side and one megapixel')
    if type(line_width) is not int or not 1 <= line_width <= 9: raise ValueError('Contour line width must be in [1,9]')
    if type(depth_tolerance) not in (int,float) or not math.isfinite(depth_tolerance) or not 0 <= depth_tolerance <= .01:
        raise ValueError('Depth tolerance must be in [0,0.01] normalized depth')
    if type(max_work) is not int or not 1 <= max_work <= 100_000_000: raise ValueError('Invalid CPU raster work budget')
    if (contour_ids is not None and (not isinstance(contour_ids,(list,tuple)) or
            any(not isinstance(x,str) for x in contour_ids))): raise ValueError('Contour IDs must be a list of IDs')
    chosen = {c['id'] for c in scene['contours']} if contour_ids is None else set(contour_ids)
    if chosen-{c['id'] for c in scene['contours']}: raise ValueError('Unknown scene contour')
    meshes = {mesh['id']:mesh for mesh in scene['meshes']}
    zbuffer = np.full((height,width),np.inf,dtype=np.float64)
    output = np.zeros((height,width),dtype=np.uint8)
    work = 0
    object_dependencies = []
    for obj in scene['objects'] if chosen else ():
        matrix = matrix_at(obj,frame)
        mvp = multiply(vp,matrix)
        mesh = meshes[obj['mesh_id']]
        object_dependencies.append({'id':obj['id'],'mesh':mesh['revision'],'transform':matrix})
        clips = [transform(mvp,[*point,1.0]) for point in mesh['vertices']]
        for indices in mesh['triangles']:
            polygon = _polygon([clips[i] for i in indices])
            for i in range(1,len(polygon)-1):
                triangle = [pixel(p,width,height) for p in (polygon[0],polygon[i],polygon[i+1])]
                if any(p is None for p in triangle): continue
                a,b,c = triangle
                denominator = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
                if abs(denominator)<1e-12: continue
                x0,x1 = max(0,math.floor(min(p[0] for p in triangle))),min(width-1,math.ceil(max(p[0] for p in triangle)))
                y0,y1 = max(0,math.floor(min(p[1] for p in triangle))),min(height-1,math.ceil(max(p[1] for p in triangle)))
                if x1<x0 or y1<y0: continue
                work += (x1-x0+1)*(y1-y0+1)
                if work>max_work: raise ValueError('CPU contour raster work budget exceeded')
                yy,xx = np.mgrid[y0:y1+1,x0:x1+1]
                xx,yy = xx+.5,yy+.5
                u = ((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/denominator
                v = ((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/denominator
                w = 1-u-v
                inside = (u>=-1e-10)&(v>=-1e-10)&(w>=-1e-10)
                depth = u*a[2]+v*b[2]+w*c[2]
                region = zbuffer[y0:y1+1,x0:x1+1]
                np.minimum(region,np.where(inside,depth,np.inf),out=region)
    contours = [c for c in scene['contours'] if c['id'] in chosen]
    low = -(line_width//2)
    high = low+line_width
    for contour in contours:
        mvp = multiply(vp,matrix_at(objects[contour['object_id']],frame))
        points = [transform(mvp,[*point,1.0]) for point in contour['points']]
        pairs = list(zip(points,points[1:]))
        if contour['closed']: pairs.append((points[-1],points[0]))
        for a,b in pairs:
            segment = _line(a,b)
            if segment is None: continue
            p0,p1 = [pixel(p,width,height) for p in segment]
            if p0 is None or p1 is None: continue
            count = max(1,math.ceil(max(abs(p1[0]-p0[0]),abs(p1[1]-p0[1]))*2))
            work += (count+1)*line_width*line_width
            if work>max_work: raise ValueError('CPU contour raster work budget exceeded')
            for step in range(count+1):
                t = step/count
                x,y,z = [p0[k]+t*(p1[k]-p0[k]) for k in range(3)]
                ix,iy = min(width-1,math.floor(x)),min(height-1,math.floor(y))
                for py in range(max(0,iy+low),min(height,iy+high)):
                    for px in range(max(0,ix+low),min(width,ix+high)):
                        if z <= zbuffer[py,px]+depth_tolerance: output[py,px]=255
    view,projection = camera_at(camera,frame)
    dependencies = {'camera':{'id':camera_id,'width':width,'height':height,'view':view,'projection':projection},
        'objects':object_dependencies,'contours':contours,'line_width':line_width,'depth_tolerance':depth_tolerance,
        'renderer':'rigid-contour-cpu-v1'}
    metadata = dict(scene_key=scene_key(scene),dependency_key=_digest(dependencies),camera_id=camera_id,
        frame=frame,contour_ids=sorted(chosen),depth_kind='opengl_normalized_0_1',
        renderer='rigid-contour-cpu-v1',raster_work=work,occlusion=True,
        limitations=['rigid geometry only','exact sampled frames; no interpolation','no antialiasing',
                     'local 3D curves; silhouettes are not inferred from Canny'])
    return Frame(width,height,output.tobytes(),mode='L'),metadata

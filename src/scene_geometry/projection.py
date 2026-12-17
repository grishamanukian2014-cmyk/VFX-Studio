"""Analytic projection from explicit matrices. Visibility here means frustum only."""
from .manifest import validate_manifest, matrix_at, camera_at, _points, _integer


def multiply(a,b):
    return [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def transform(matrix, point):
    return [sum(matrix[i][j]*point[j] for j in range(4)) for i in range(4)]


def select(scene, object_id, camera_id, frame):
    _integer(frame,'render frame',scene['frame_start'],scene['frame_end'])
    objects = {obj['id']:obj for obj in scene['objects']}
    cameras = {camera['id']:camera for camera in scene['cameras']}
    if object_id is not None and object_id not in objects: raise ValueError('Unknown scene object')
    if camera_id not in cameras: raise ValueError('Unknown scene camera')
    camera = cameras[camera_id]
    view,projection = camera_at(camera,frame)
    return objects,camera,multiply(projection,view)


def pixel(clip, width, height):
    if clip[3] <= 1e-12: return None
    x,y,z = [clip[i]/clip[3] for i in range(3)]
    return ((x+1)*width/2,(1-y)*height/2,(z+1)/2)


def project_points(scene, object_id, camera_id, frame, points):
    """Return x/y in top-left pixel-edge coordinates and normalized depth.

    x=width/2,y=height/2 is the optical center for a centered projection.
    `in_frame` says only that the point lies in the clip frustum, not that it
    survives occlusion. Points behind the camera have None screen coordinates.
    """
    scene = validate_manifest(scene)
    objects,camera,vp = select(scene,object_id,camera_id,frame)
    matrix = multiply(vp,matrix_at(objects[object_id],frame))
    result = []
    for point in _points(points,'projection points',16_384,0):
        clip = transform(matrix,[*point,1.0])
        p = pixel(clip,camera['width'],camera['height'])
        in_frame = p is not None and all(-clip[3]-1e-10 <= clip[i] <= clip[3]+1e-10 for i in range(3))
        result.append(dict(x=p[0] if p else None,y=p[1] if p else None,depth=p[2] if p else None,
                           in_frame=bool(in_frame)))
    return result

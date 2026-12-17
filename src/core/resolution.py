"""Align source geometry before validation; shared by CLI and job submission."""
from copy import deepcopy
from pathlib import Path
import math


def align(width, height, multiple=16, limit=1920):
    if not all(math.isfinite(v) and v > 0 for v in (width, height, multiple, limit)):
        raise ValueError('Invalid source dimensions')
    scale = min(1, limit/width, limit/height)
    return tuple(max(multiple, min(limit//multiple*multiple, int(v*scale/multiple+.5)*multiple)) for v in (width, height))


def normalize(spec, capabilities, inputs=None, metadata=None):
    result = deepcopy(spec)
    for key,default in (('steps',30),('guidance',5)):
        if result.get(key) is None:
            result[key] = capabilities.get('default_'+key,default)
    inputs = inputs if inputs is not None else spec.get('inputs', {})
    source = inputs.get('source') or next(iter(inputs.get('controls', {}).values()), None)
    width, height = spec.get('width'), spec.get('height')
    width = 832 if width is None else width
    height = 480 if height is None else height
    if source:
        if metadata is not None:
            item = metadata.get(source)
            if item is None: raise ValueError('Input asset is missing; import it again')
            width, height = item['width'], item['height']
            if spec.get('match_source', False):
                result['frames'], result['fps'] = int(item['frames']), float(item['fps'])
        else:
            import cv2
            capture = cv2.VideoCapture(str(Path(source)))
            try:
                ok, frame = capture.read()
                if not ok: raise ValueError(f'Cannot decode source geometry: {source}')
                height, width = frame.shape[:2]
                if spec.get('match_source', False):
                    result['frames'] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    result['fps'] = capture.get(cv2.CAP_PROP_FPS)
            finally: capture.release()
    result['width'], result['height'] = align(width, height, capabilities.get('dimension_multiple', 1),
                                             capabilities.get('max_long_side',1920))
    if spec.get('match_source', False) and source:
        if result['frames'] < 1 or not math.isfinite(result['fps']) or result['fps'] <= 0:
            raise ValueError('Cannot read source frame count/FPS')
    fixed_fps = capabilities.get('fixed_fps')
    if fixed_fps:
        if spec.get('match_source',False) and source:
            result['frames'] = max(1,math.ceil(result['frames']*fixed_fps/result['fps']-1e-7))
        result['fps'] = fixed_fps
    return result

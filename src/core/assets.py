"""Managed local asset storage; request-supplied paths never reach a worker."""
from pathlib import Path
from .configuration import read_json, save_json


class AssetStore:
    def __init__(self, data_dir):
        self.folder = data_dir / 'media'
        self.folder.mkdir(parents=True, exist_ok=True)
        self.items = {}
        for file in self.folder.glob('*.json'):
            import re
            if not re.fullmatch(r'[0-9a-f]{32}',file.stem): continue
            item = read_json(file)
            if item and item.get('id') == file.stem:
                path = Path(item['path']).resolve()
                if path.parent == self.folder.resolve() and path.is_file(): self.items[item['id']] = item

    def inspect(self, ident, path, name, role):
        if role == 'tracking':
            from .tracking import parse_tracking, tracking_metadata
            document = parse_tracking(path.read_bytes())
            return {'id':ident,'role':role,'name':name,'path':str(path),
                    **tracking_metadata(document),'url':f'/api/v1/assets/{ident}'}
        import cv2
        import math
        if role in ('reference','end_frame'):
            import numpy as np
            image = cv2.imdecode(np.frombuffer(path.read_bytes(),dtype='uint8'),cv2.IMREAD_COLOR)
            if image is None: raise ValueError('Не удалось прочитать изображение.')
            height, width = image.shape[:2]
            metadata = {'width': width, 'height': height}
        else:
            cap = cv2.VideoCapture(str(path))
            try:
                ok, image = cap.read()
                fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if not ok or not math.isfinite(fps) or fps <= 0 or not math.isfinite(frames) or frames <= 0:
                    raise ValueError('Не удалось прочитать видео.')
                height, width = image.shape[:2]
                metadata = {'width': width, 'height': height, 'fps': fps, 'frames': int(frames), 'duration': frames/fps}
            finally: cap.release()
        scale = min(1, 640/max(width, height))
        thumb = cv2.resize(image, (max(1, int(width*scale)), max(1, int(height*scale))))
        ok, encoded = cv2.imencode('.jpg',thumb)
        if not ok: raise ValueError('Cannot save thumbnail')
        (self.folder / (ident+'.thumb.jpg')).write_bytes(encoded.tobytes())
        return {'id': ident, 'role': role, 'name': name, 'path': str(path), **metadata,
            'url': f'/api/v1/assets/{ident}', 'thumbnail': f'/api/v1/assets/{ident}/thumbnail'}

    def add(self, item):
        save_json(self.folder / (item['id']+'.json'), item)
        self.items[item['id']] = item

    def resolve(self, spec):
        def asset(ident, role):
            if role == 'tracking': raise ValueError('Точки трекинга доступны для просмотра; модель не принимает их как видео.')
            item = self.items.get(ident)
            if not item or item['role'] != role: raise ValueError('Заново импортируйте материал: '+role)
            if role not in ('reference','end_frame'):
                last = int((spec['frames']-1)*item['fps']/spec['fps']+.5)
                if last >= item.get('frames', round(item['duration']*item['fps'])):
                    raise ValueError('Слишком короткое видео: '+role)
            if not Path(item['path']).is_file(): raise ValueError('Файл материала удалён: '+role)
            return item['path']
        inputs = spec.get('inputs', {})
        result = {'references': [asset(i, 'reference') for i in inputs.get('references', [])],
            'controls': {kind: asset(ident, kind) for kind, ident in inputs.get('controls', {}).items()}}
        for role in ('source', 'mask', 'end_frame'):
            if inputs.get(role): result[role] = asset(inputs[role], role)
        return result

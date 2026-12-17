"""Bounded, transient Blender preview state; never loads an inference backend."""
from collections import OrderedDict, deque
from copy import deepcopy
import struct
import threading
import time
import uuid

MAX_PREVIEW_BYTES = 2 * 1024 * 1024
MAX_PREVIEW_SIDE = 1280


def validated_preview(data: bytes) -> bytes:
    """Check encoded dimensions before decoding and normalize to a small JPEG."""
    if not data or len(data) > MAX_PREVIEW_BYTES:
        raise ValueError('Предпросмотр должен быть меньше 2 МБ.')
    width = height = 0
    if data.startswith(b'\x89PNG\r\n\x1a\n') and len(data) >= 33 and data[12:16] == b'IHDR':
        width, height = struct.unpack('>II', data[16:24])
    elif data.startswith(b'\xff\xd8'):
        pos = 2
        while pos < len(data):
            if data[pos] != 255: break
            while pos < len(data) and data[pos] == 255: pos += 1
            if pos >= len(data): break
            marker = data[pos]; pos += 1
            if marker in (0xD9, 0xDA): break
            if marker == 0x01 or 0xD0 <= marker <= 0xD8: continue
            if pos + 2 > len(data): break
            length = int.from_bytes(data[pos:pos+2], 'big')
            if length < 2 or pos + length > len(data): break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if length >= 8:
                    height, width = struct.unpack('>HH', data[pos+3:pos+7])
                break
            pos += length
    if not (0 < width <= MAX_PREVIEW_SIDE and 0 < height <= MAX_PREVIEW_SIDE):
        raise ValueError('Нужен PNG/JPEG с размером не больше 1280 px по каждой стороне.')
    import cv2
    import numpy as np
    pixels = cv2.imdecode(np.frombuffer(data, dtype='uint8'), cv2.IMREAD_COLOR)
    if pixels is None or pixels.shape[:2] != (height, width):
        raise ValueError('Не удалось прочитать кадр Blender.')
    ok, encoded = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok: raise ValueError('Не удалось подготовить предпросмотр.')
    return encoded.tobytes()


class BlenderBridge:
    def __init__(self, *, clock=time.time):
        self.clock = clock
        self.sessions = OrderedDict()
        self.revision = 0
        self.deliveries = deque(maxlen=16)
        self.lock = threading.Lock()

    def _touch(self, state):
        self.revision += 1
        state.update(revision=self.revision, updated=self.clock())

    def create(self, scene, first, last):
        if last < first: raise ValueError('Конец диапазона раньше начала.')
        with self.lock:
            ident = uuid.uuid4().hex
            state = dict(id=ident, revision=0, status='live', scene=scene, frame=first,
                         frame_start=first, frame_end=last, kind='viewport', message='',
                         updated=0, image_url=None, asset=None, prompt='', asset_revision=0,
                         image=None)
            self._touch(state)
            self.sessions[ident] = state
            while len(self.sessions) > 4: self.sessions.popitem(last=False)
            return self._public(state)

    def _public(self, state):
        return deepcopy({k: v for k, v in state.items() if k != 'image'})

    def current(self):
        with self.lock:
            if not self.sessions:
                return dict(id=None, revision=0, status='disconnected', scene='', frame=0,
                            frame_start=0, frame_end=0, kind='viewport', message='',
                            updated=0, image_url=None, asset=None, prompt='', asset_revision=0, deliveries=[])
            state = self._public(next(reversed(self.sessions.values())))
            state['deliveries'] = deepcopy(list(self.deliveries))
            if state['status'] in ('live', 'rendering', 'uploading') and self.clock()-state['updated'] > 20:
                state.update(status='disconnected', message='Ожидаем соединение с Blender.')
            return state

    def update(self, ident, changes, *, asset=None):
        with self.lock:
            state = self.sessions[ident]
            first = changes.get('frame_start', state['frame_start'])
            last = changes.get('frame_end', state['frame_end'])
            if last < first: raise ValueError('Конец диапазона раньше начала.')
            self._touch(state)
            state.update(changes)
            if asset is not None:
                state['asset'] = deepcopy({k:v for k,v in asset.items() if k != 'path'})
                state['asset_revision'] = state['revision']
                self.deliveries.append(dict(revision=state['revision'], asset=deepcopy(state['asset']),
                                            prompt=state['prompt']))
            return self._public(state)

    def set_frame(self, ident, data, frame, kind):
        with self.lock:
            state = self.sessions[ident]
            if state['status'] in ('stopped', 'completed', 'error'):
                raise ValueError('Эта сессия Blender уже завершена.')
            self._touch(state)
            state.update(image=data, frame=frame, kind=kind)
            state['image_url'] = f'/api/v1/integrations/blender/sessions/{ident}/preview?v={state["revision"]}'
            return self._public(state)

    def image(self, ident):
        with self.lock:
            data = self.sessions[ident]['image']
            if data is None: raise KeyError(ident)
            return data

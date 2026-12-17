"""Bounded live-preview worker. No Blender API calls are made in this module."""
import queue
import struct
import time
import threading
import time
import uuid
import zlib

from .protocol import VFXStudioError, request_json, upload_file, upload_preview


def encode_png(width, height, pixels):
    """Encode bottom-up RGBA framebuffer bytes without Pillow or NumPy."""
    if not 0 < width <= 1280 or not 0 < height <= 1280 or len(pixels) != width * height * 4:
        raise VFXStudioError('Некорректный размер буфера предпросмотра.')
    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff)
    stride = width * 4
    raw = b''.join(b'\0' + pixels[row * stride:(row + 1) * stride] for row in range(height - 1, -1, -1))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 3)) + chunk(b'IEND', b''))


def bounded_png(width, height, pixels):
    """Noise in a large viewport must not exceed the API's 2 MB limit."""
    payload = encode_png(width, height, pixels)
    while len(payload) > 2 * 1024 * 1024:
        new_width, new_height = max(1, width // 2), max(1, height // 2)
        pixels = b''.join(pixels[(y * 2 * width + x * 2) * 4:(y * 2 * width + x * 2) * 4 + 4]
                          for y in range(new_height) for x in range(new_width))
        width, height = new_width, new_height
        payload = encode_png(width, height, pixels)
    return payload


class PreviewBridge:
    """One latest frame, one pending export, and one worker per connection.

    All constructor arguments and queued data are ordinary Python values.
    The owner drains events from a Blender timer to update its UI safely.
    """
    def __init__(self, api_url, token, scene, first, last, status='live', heartbeat_interval=5):
        self.api_url, self.token = api_url, token
        self.scene, self.first, self.last = str(scene), int(first), int(last)
        self.session_id = None
        self.events = queue.SimpleQueue()
        self._condition = threading.Condition()
        self._frame = None
        self._state = {'status': status}
        self._upload = None
        self._closing = False
        self._http_lock = threading.RLock()
        self._current = {'status': status}
        self._heartbeat_stop = threading.Event()
        self._heartbeat_interval = min(5.0, max(0.02, float(heartbeat_interval)))
        self._thread = threading.Thread(target=self._run, name='VFXStudioPreview', daemon=True)
        self._thread.start()

    @property
    def alive(self):
        return self._thread.is_alive()

    @property
    def closing(self):
        return self._closing

    def state(self, **value):
        with self._condition:
            if self._closing: return
            self._state.update(value)
            self._condition.notify()

    def frame(self, frame, *, pixels=None, size=None, png=None, kind='viewport'):
        with self._condition:
            if self._closing: return
            self._frame = (int(frame), kind, pixels, size, png)
            self._condition.notify()

    def upload(self, path, role, prompt='', *, edge_settings=None):
        with self._condition:
            if self._closing or self._upload is not None:
                raise VFXStudioError('Дождитесь окончания предыдущей отправки.')
            self._upload = (path, role, str(prompt), edge_settings)
            self._condition.notify()

    def close(self, status='stopped', message=''):
        with self._condition:
            if status: self._state.update(status=status, message=message)
            self._closing = True
            self._frame = None
            self._condition.notify()

    def _patch(self, value):
        with self._http_lock:
            self._current.update(value)
            return request_json(self.api_url, f'/api/v1/integrations/blender/sessions/{self.session_id}',
                                value, self.token, method='PATCH')

    def _heartbeat(self):
        while not self._heartbeat_stop.wait(self._heartbeat_interval):
            try:
                with self._http_lock:
                    value = {'status': self._current['status']}
                    if 'frame' in self._current: value['frame'] = self._current['frame']
                    self._patch(value)
            except Exception:
                pass

    def _run(self):
        try:
            session = request_json(self.api_url, '/api/v1/integrations/blender/sessions',
                                   {'scene': self.scene, 'frame_start': self.first, 'frame_end': self.last}, self.token)
            self.session_id = uuid.UUID(str(session.get('id', ''))).hex
            self.events.put(('connected', self.session_id))
            threading.Thread(target=self._heartbeat, name='VFXStudioHeartbeat', daemon=True).start()
            heartbeat = time.monotonic()
            current = {'status': 'live'}
            while True:
                with self._condition:
                    if not self._state and self._frame is None and self._upload is None and not self._closing:
                        self._condition.wait(timeout=1)
                    state, self._state = self._state, {}
                    frame, self._frame = self._frame, None
                    upload, self._upload = self._upload, None
                    closing = self._closing
                if state:
                    current.update(state)
                    self._patch(state)
                    heartbeat = time.monotonic()
                if closing: break
                if frame:
                    index, kind, pixels, size, png = frame
                    if current['status'] in ('live', 'rendering'):
                        payload = png if png is not None else bounded_png(size[0], size[1], pixels)
                        upload_preview(self.api_url, self.session_id, payload, index, kind, self.token)
                        current['frame'] = index
                        with self._http_lock: self._current['frame'] = index
                if upload:
                    path, role, prompt, edge_settings = upload
                    self._patch({'status': 'uploading', 'message': 'Отправка материала из Blender…'})
                    self.events.put(('status', 'uploading'))
                    asset = upload_file(self.api_url, '/api/v1/assets', 'source' if edge_settings is not None else role, path, self.token)
                    if edge_settings is not None:
                        job = request_json(self.api_url, '/api/v1/edge-jobs', {'source': asset['id'], **edge_settings}, self.token)
                        while job['status'] in ('queued', 'running'):
                            if self.closing:
                                request_json(self.api_url, '/api/v1/edge-jobs/'+job['id']+'/cancel', {}, self.token)
                                raise VFXStudioError('Создание контуров отменено.')
                            time.sleep(0.2)
                            job = request_json(self.api_url, '/api/v1/edge-jobs/'+job['id'], token=self.token, method='GET')
                        if job['status'] != 'completed': raise VFXStudioError(job.get('error') or 'Не удалось создать контуры.')
                        asset = job['asset']
                    ident = uuid.UUID(str(asset.get('id', ''))).hex
                    self._patch({'status': 'completed', 'asset_id': ident, 'prompt': prompt,
                                 'message': 'Материал из Blender подключён.'})
                    current.update(status='completed', asset_id=ident)
                    self.events.put(('asset', asset))
                    heartbeat = time.monotonic()
                if time.monotonic() - heartbeat >= 5:
                    self._patch({'status': current['status'], **({'frame': current['frame']} if 'frame' in current else {})})
                    heartbeat = time.monotonic()
        except Exception as exc:
            self.events.put(('error', str(exc)))
            if self.session_id:
                try: self._patch({'status': 'error', 'message': str(exc)[:1000]})
                except Exception: pass
        finally:
            self._heartbeat_stop.set()

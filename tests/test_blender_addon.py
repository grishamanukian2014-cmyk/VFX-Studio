"""Pure-Python checks for the optional Blender bridge.

Blender's ``bpy`` module is intentionally not imported by the test runner.
The protocol module is loaded directly and exercised against a local HTTP
server, which catches multipart/API regressions without pretending to render
inside Blender.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
import tempfile
import threading
import sys
import time
import types
from unittest.mock import patch
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "blender_addon" / "vfx_studio_ai" / "protocol.py"
SPEC = importlib.util.spec_from_file_location("vfx_studio_protocol", PROTOCOL_PATH)
protocol = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(protocol)
# Load the pure worker as a package without importing Blender's bpy module.
package = types.ModuleType('_tested_vfx_blender')
package.__path__ = [str(PROTOCOL_PATH.parent)]
sys.modules[package.__name__] = package
sys.modules[package.__name__ + '.protocol'] = protocol
LIVE_SPEC = importlib.util.spec_from_file_location(package.__name__ + '.live', PROTOCOL_PATH.with_name('live.py'))
live = importlib.util.module_from_spec(LIVE_SPEC)
LIVE_SPEC.loader.exec_module(live)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests = []
    send_error_response = False

    def log_message(self, *_args):
        pass

    def _send(self, status, value):
        import json

        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/v1/health":
            self._send(200, {"status": "ok", "api_version": 1})
        else:
            self._send(404, {"detail": "missing"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length)
        self.__class__.requests.append((self.path, dict(self.headers), payload))
        if self.send_error_response:
            self._send(400, {"detail": [{"msg": "bad upload"}]})
        else:
            self._send(201, {"id": "a" * 32, "role": "source", "name": "clip.mp4"})

    def do_PATCH(self):
        length = int(self.headers.get('Content-Length', '0'))
        payload = self.rfile.read(length)
        self.__class__.requests.append((self.path, dict(self.headers), payload))
        self._send(200, {'id': 'a' * 32})


class BlenderAddonProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _Handler.requests = []
        _Handler.send_error_response = False
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def test_health_uses_api_route(self):
        self.assertEqual(protocol.get_json(self.url, "/api/v1/health")["status"], "ok")

    def test_upload_streams_multipart_and_returns_asset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            path.write_bytes(b"rendered-video")
            result = protocol.upload_file(self.url, "/api/v1/assets", "source", path)
        self.assertEqual(result["id"], "a" * 32)
        route, headers, body = _Handler.requests[-1]
        self.assertEqual(route, "/api/v1/assets")
        self.assertIn("multipart/form-data; boundary=", headers["Content-Type"])
        self.assertIn(b'name="role"', body)
        self.assertIn(b"\r\nsource\r\n", body)
        self.assertIn(b'filename="clip.mp4"', body)
        self.assertIn(b"rendered-video", body)

    def test_rejects_unsafe_endpoint_and_token(self):
        with self.assertRaises(protocol.VFXStudioError):
            protocol.get_json(self.url + "/?token=leak", "/api/v1/health")
        with self.assertRaises(protocol.VFXStudioError):
            protocol.get_json(self.url, "/api/v1/health", "bad\nheader")

    def test_surfaces_structured_http_errors(self):
        _Handler.send_error_response = True
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "clip.mp4"
                path.write_bytes(b"rendered-video")
                with self.assertRaisesRegex(protocol.VFXStudioError, "bad upload"):
                    protocol.upload_file(self.url, "/api/v1/assets", "source", path)
        finally:
            _Handler.send_error_response = False

    def test_live_json_and_preview_contract(self):
        result = protocol.request_json(self.url, '/api/v1/integrations/blender/sessions',
                                       {'scene': 'Камера', 'frame_start': 1, 'frame_end': 30})
        self.assertEqual(result['id'], 'a' * 32)
        protocol.request_json(self.url, '/api/v1/integrations/blender/sessions/' + 'a' * 32,
                              {'status': 'live', 'frame': 7}, method='PATCH')
        payload = live.encode_png(1, 1, b'\xff\x00\x00\xff')
        protocol.upload_preview(self.url, 'a' * 32, payload, 7, 'viewport')
        route, _, body = _Handler.requests[-1]
        self.assertTrue(route.endswith('/frame'))
        self.assertIn(b'name="frame"\r\n\r\n7', body)
        self.assertIn(b'name="kind"\r\n\r\nviewport', body)
        self.assertIn(payload, body)


class BlenderPreviewTests(unittest.TestCase):
    def test_png_flips_framebuffer_rows_and_preserves_colors(self):
        import cv2
        import numpy as np
        png = live.encode_png(1, 2, b'\xff\x00\x00\xff\x00\x00\xff\xff')
        image = cv2.imdecode(np.frombuffer(png, dtype='uint8'), cv2.IMREAD_UNCHANGED)
        self.assertEqual(image.tolist(), [[[255, 0, 0, 255]], [[0, 0, 255, 255]]])

    def test_noisy_large_frame_is_downsized_below_transport_limit(self):
        import cv2
        import numpy as np
        pixels = np.random.default_rng(2026).integers(0, 256, (960, 960, 4), dtype='uint8').tobytes()
        png = live.bounded_png(960, 960, pixels)
        self.assertLessEqual(len(png), 2 * 1024 * 1024)
        image = cv2.imdecode(np.frombuffer(png, dtype='uint8'), cv2.IMREAD_UNCHANGED)
        self.assertEqual(image.shape[:2], (480, 480))

    def test_worker_replaces_pending_frames_and_closes(self):
        entered, release = threading.Event(), threading.Event()
        sent, requests = [], []
        def json_call(_base, route, value=None, _token='', **_kwargs):
            requests.append((route, value))
            if route.endswith('/sessions'):
                entered.set()
                release.wait(5)
            return {'id': 'a' * 32}
        def send(_base, _session, _payload, frame, _kind, _token=''):
            sent.append(frame)
        with patch.object(live, 'request_json', json_call), patch.object(live, 'upload_preview', send):
            bridge = live.PreviewBridge('http://127.0.0.1:1', '', 'Scene', 1, 30)
            self.assertTrue(entered.wait(2))
            for frame in range(1, 101): bridge.frame(frame, pixels=b'\xff\0\0\xff', size=(1, 1))
            release.set()
            deadline = time.monotonic() + 3
            while not sent and time.monotonic() < deadline: time.sleep(0.01)
            bridge.close()
            bridge._thread.join(timeout=3)
            self.assertEqual(sent, [100])
            self.assertFalse(bridge.alive)
            self.assertEqual(bridge.session_id, 'a' * 32)
            self.assertTrue(any(value and value.get('status') == 'stopped' for _, value in requests))

    def test_upload_keeps_heartbeat_running_on_separate_connection(self):
        entered, release, heartbeated = threading.Event(), threading.Event(), threading.Event()
        requests = []
        def json_call(_base, route, value=None, _token='', **_kwargs):
            requests.append((route, value))
            if entered.is_set() and value and value.get('status') == 'uploading': heartbeated.set()
            return {'id': 'a' * 32}
        def upload(*_args):
            entered.set()
            release.wait(3)
            return {'id': 'b' * 32, 'role': 'source'}
        with patch.object(live, 'request_json', json_call), patch.object(live, 'upload_file', upload):
            bridge = live.PreviewBridge('http://127.0.0.1:1', '', 'Scene', 1, 30, heartbeat_interval=0.02)
            bridge.upload(Path('render.mp4'), 'source')
            self.assertTrue(entered.wait(2))
            self.assertTrue(heartbeated.wait(2), 'Heartbeat stalled during file upload')
            release.set()
            deadline = time.monotonic() + 2
            while not any(value and value.get('status') == 'completed' for _, value in requests) and time.monotonic() < deadline:
                time.sleep(0.01)
            bridge.close(status=None)
            bridge._thread.join(timeout=2)
            self.assertFalse(bridge.alive)
            self.assertTrue(any(value and value.get('asset_id') == 'b' * 32 for _, value in requests))


def run_blender_runtime_smoke():
    """Run explicitly with Blender --background --python thisfile -- --blender-smoke."""
    import bpy
    import json
    sys.path.insert(0, str(ROOT / 'blender_addon'))
    import vfx_studio_ai as addon
    addon.register()
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples, scene.cycles.device = 1, 'CPU'
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 64, 48, 100
    scene.frame_start, scene.frame_end, scene.frame_step = 1, 2, 3
    scene.frame_set(2)
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_depth = '32'
    scene.render.filepath = '//original-output.exr'
    settings = scene.vfx_studio_ai
    settings.api_url = next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--api-url=')), 'http://127.0.0.1:7884')
    settings.open_after_upload = False
    requested_folder = Path(next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--output-dir=')), str(ROOT.parent.parent / 'work' / 'blender-live-smoke')))
    folder = requested_folder.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    settings.export_directory = str(requested_folder if '--relative-export-dir' in sys.argv else folder)
    assert addon._export_folder(settings) == folder
    settings.prompt = 'Blender native export test'
    evidence = {'blender': bpy.app.version_string, 'registration': True, 'exports': []}
    try:
        for kind, role in (('animation', 'source'), ('frame', 'end_frame')):
            settings.last_asset_id = ''
            settings.frame_role = role if role != 'source' else 'reference'
            result = bpy.ops.vfx_studio.export_animation() if kind == 'animation' else bpy.ops.vfx_studio.export_frame()
            assert 'FINISHED' in result, (kind, result)
            deadline = time.monotonic() + 30
            while not settings.last_asset_id and time.monotonic() < deadline:
                addon._poll()
                time.sleep(0.05)
            assert settings.last_asset_id, settings.last_message
            asset = addon.get_json(settings.api_url, '/api/v1/assets/' + settings.last_asset_id + '/metadata')
            assert asset['role'] == role, asset
            if kind == 'animation': assert asset['frames'] == 2, asset
            assert (asset['width'], asset['height']) == (64, 48), asset
            assert scene.render.image_settings.file_format == 'OPEN_EXR'
            assert scene.render.image_settings.color_depth == '32'
            assert (scene.frame_start, scene.frame_end, scene.frame_step, scene.frame_current) == (1, 2, 3, 2)
            assert scene.render.filepath == '//original-output.exr'
            current = addon.get_json(settings.api_url, '/api/v1/integrations/blender')
            assert current['asset']['id'] == settings.last_asset_id, current
            assert current['image_url'] and current['kind'] == 'render', current
            evidence['exports'].append({'role': role, 'asset': asset, 'preview': current['image_url'], 'settings_restored': True})
            deadline = time.monotonic() + 5
            while addon._bridge is not None and time.monotonic() < deadline:
                addon._poll()
                time.sleep(0.05)
        # Exercise the same cancellation handler with a valid pre-existing
        # movie: even when a file exists it must never be uploaded on cancel.
        calls = []
        addon._bridge = types.SimpleNamespace(upload=lambda *_args: calls.append('upload'), close=lambda **_args: calls.append('close'))
        addon._bridge_scene = scene
        original = addon._save_render_settings(scene)
        destination = next(folder.glob('*.mp4'))
        addon._configure_video(scene, destination, 1, 2)
        addon._render_job = {'scene': scene, 'original': original, 'kind': 'animation', 'destination': destination,
                            'role': 'source', 'prompt': ''}
        addon._on_render_cancel(scene)
        addon._finish_export()
        assert 'upload' not in calls and 'close' in calls
        assert scene.frame_step == 3 and scene.render.image_settings.file_format == 'OPEN_EXR'
        evidence['cancelled_export_rejects_existing_file'] = True
        # A delayed connection event must not hide the render error.
        error_message = settings.last_message
        addon._bridge = types.SimpleNamespace(events=__import__('queue').SimpleQueue(), closing=True, alive=True,
                                              close=lambda **_args: None)
        addon._bridge.events.put(('connected', 'a' * 32))
        addon._poll()
        assert settings.last_message == error_message and 'отменён' in error_message, settings.last_message
        evidence['late_connected_preserves_error'] = True
        evidence['export_directory'] = str(folder)
        print('BLENDER_NATIVE_SMOKE_OK', json.dumps(evidence, ensure_ascii=False))
        (folder / 'validation.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    finally:
        addon.unregister()
        assert not hasattr(bpy.types.Scene, 'vfx_studio_ai')


def run_blender_viewport_smoke():
    """A separate factory Blender window exercises its actual GPU draw API."""
    import bpy
    import json
    import hashlib
    from urllib.request import urlopen
    sys.path.insert(0, str(ROOT / 'blender_addon'))
    import vfx_studio_ai as addon
    addon.register()
    scene = bpy.context.scene
    settings = scene.vfx_studio_ai
    settings.api_url = next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--api-url=')), 'http://127.0.0.1:7884')
    settings.preview_size, settings.preview_interval = 320, 0.25
    settings.open_after_upload = False
    folder = Path(next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--output-dir=')), str(ROOT.parent.parent / 'work' / 'blender-live-smoke'))).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    evidence = {'blender': bpy.app.version_string, 'frames': []}
    test = {'phase': 0, 'deadline': time.monotonic() + 35, 'last_hash': None}

    def finish(error=None):
        if error: evidence['error'] = str(error)
        addon.unregister()
        evidence['unregistered'] = not hasattr(bpy.types.Scene, 'vfx_studio_ai')
        (folder / 'viewport-validation.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
        print('BLENDER_VIEWPORT_SMOKE', json.dumps(evidence, ensure_ascii=False), flush=True)
        bpy.ops.wm.quit_blender()

    def tick():
        try:
            if time.monotonic() > test['deadline']: raise AssertionError('Timed out: ' + settings.last_message)
            if test['phase'] == 0:
                window = bpy.context.window_manager.windows[0]
                area = next(area for area in window.screen.areas if area.type == 'VIEW_3D')
                region = next(region for region in area.regions if region.type == 'WINDOW')
                scene.frame_set(1)
                with bpy.context.temp_override(window=window, area=area, region=region):
                    assert 'FINISHED' in bpy.ops.vfx_studio.live_start()
                test['phase'] = 1
                return 0.25
            current = addon.get_json(settings.api_url, '/api/v1/integrations/blender')
            if current['status'] == 'error': raise AssertionError(current['message'])
            if current['image_url'] and current['frame'] == test['phase']:
                image = urlopen(settings.api_url + current['image_url'], timeout=3).read()
                digest = hashlib.sha256(image).hexdigest()
                if test['last_hash'] == digest: return 0.25
                evidence['frames'].append({'frame': current['frame'], 'hash': digest, 'kind': current['kind']})
                (folder / f'viewport-{current["frame"]}.jpg').write_bytes(image)
                test['last_hash'] = digest
                if test['phase'] == 1:
                    bpy.data.objects['Cube'].location.x = 2
                    scene.frame_set(2)
                    test['phase'] = 2
                elif test['phase'] == 2:
                    settings.preview_view = 'CAMERA'
                    scene.frame_set(3)
                    test['phase'] = 3
                else:
                    bpy.ops.vfx_studio.live_stop()
                    finish()
                    return None
            return 0.25
        except Exception as exc:
            finish(exc)
            return None

    bpy.app.timers.register(tick, first_interval=2)


class BlenderAddonSourceChecks(unittest.TestCase):
    def test_addon_source_compiles_without_importing_bpy(self):
        source = (ROOT / "blender_addon" / "vfx_studio_ai" / "__init__.py").read_text(encoding="utf-8")
        compile(source, "blender_addon/vfx_studio_ai/__init__.py", "exec")
        self.assertIn("render_animation", source)
        self.assertIn("end_frame", source)


if __name__ == "__main__":
    if '--blender-smoke' in sys.argv: run_blender_runtime_smoke()
    elif '--blender-viewport-smoke' in sys.argv: run_blender_viewport_smoke()
    else: unittest.main()

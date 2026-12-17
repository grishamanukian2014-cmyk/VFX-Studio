"""Protocol-only tests for the Blender add-on (Blender itself is not required)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import importlib.util
import sys
import tempfile
import threading
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'blender_addon'))
_spec=importlib.util.spec_from_file_location('vfx_studio_protocol',Path(__file__).resolve().parents[1]/'blender_addon/vfx_studio_ai/protocol.py')
_module=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_module)
VFXStudioError, get_json, upload_file = _module.VFXStudioError, _module.get_json, _module.upload_file


class Handler(BaseHTTPRequestHandler):
    received = None
    def do_GET(self):
        if self.path == '/api/v1/health':
            body=json.dumps({'status':'ok','api_version':1}).encode()
            self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        else: self.send_error(404)
    def do_POST(self):
        length=int(self.headers.get('Content-Length','0')); type(self).received=self.rfile.read(length)
        body=json.dumps({'id':'a'*32,'role':'source','name':'from Blender.mp4'}).encode()
        self.send_response(201); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self,*args): pass


class BlenderProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler); cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True); cls.thread.start(); cls.url=f'http://127.0.0.1:{cls.server.server_port}'
    @classmethod
    def tearDownClass(cls): cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def test_health_and_streaming_multipart_upload(self):
        self.assertEqual(get_json(self.url,'/api/v1/health')['status'],'ok')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'сцена.mp4'; payload=b'frame-data-'*10000; path.write_bytes(payload)
            result=upload_file(self.url,'/api/v1/assets','source',path,chunk_size=7)
        self.assertEqual(result['role'],'source')
        received=Handler.received
        self.assertIn(b'name="role"',received); self.assertIn(b'\r\n\r\nsource\r\n',received)
        self.assertIn(b'filename="',received); self.assertIn(payload,received)

    def test_invalid_url_and_http_errors_are_readable(self):
        with self.assertRaisesRegex(VFXStudioError,'http://'):
            get_json('file:///tmp/nope','/api/v1/health')
        with self.assertRaises(VFXStudioError): get_json(self.url,'/missing')


if __name__=='__main__': unittest.main()

import json
import sys
import threading
import unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from desktop_account import AccountBridge, account_router


class DesktopAccountTests(unittest.TestCase):
    def test_rejects_insecure_or_non_origin_server(self):
        for origin in ('http://example.com', 'https://user:secret@example.com', 'https://example.com/path',
                       'file:///tmp/account', 'https://example.com?url=x'):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                AccountBridge(origin)

    def test_cloud_login_cookie_csrf_status_logout_and_redaction(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def reply(self, data, status=200, cookie=None):
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                if cookie: self.send_header('Set-Cookie', cookie)
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                calls.append((self.path, body, self.headers.get('X-CSRF-Token')))
                if self.path.endswith('/login'):
                    self.reply({'user': {'email':body['email']}, 'csrf_token':'fixture-csrf'},
                               cookie='vfx_session=fixture-secret; Path=/; HttpOnly')
                else:
                    if self.headers.get('X-CSRF-Token') != 'fixture-csrf':
                        self.reply({'detail':'CSRF failed'},403)
                    else: self.reply({'ok':True})

            def do_GET(self):
                if self.headers.get('Cookie') != 'vfx_session=fixture-secret':
                    return self.reply({'detail':'Unauthorized'},401)
                if self.path.endswith('/session'):
                    self.reply({'user':{'email':'fixture@example.com'}, 'csrf_token':'fixture-csrf'})
                else:
                    self.reply({'cloud_plan':{'name':'Creator'}, 'jobs':[{'private':'job'}],
                                'licenses':[{'edition':'commercial','status':'active','key':'PRIVATE-KEY'}]})

        server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            origin = f'http://127.0.0.1:{server.server_port}'
            with patch.dict('os.environ', {'VFX_ACCOUNT_ORIGIN':origin}):
                app = FastAPI(); app.include_router(account_router())
            with TestClient(app) as client:
                self.assertFalse(client.get('/api/v1/account').json()['connected'])
                response = client.post('/api/v1/account/login',json={'email':'fixture@example.com','password':'fixture-password'})
                self.assertEqual(response.status_code,200,response.text)
                self.assertTrue(response.json()['connected'])
                self.assertEqual(response.json()['plan'],'Creator')
                for secret in ('PRIVATE-KEY','fixture-secret','fixture-csrf','fixture-password','private'):
                    self.assertNotIn(secret,response.text)
                self.assertEqual(client.post('/api/v1/account/logout').status_code,200)
                self.assertFalse(client.get('/api/v1/account').json()['connected'])
                self.assertEqual(calls[-1][2],'fixture-csrf')
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__': unittest.main()

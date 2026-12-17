"""Desktop-only account bridge. Credentials and cloud cookies never go to disk."""
import json
import os
import sys
import threading
from pathlib import Path
from http.cookiejar import CookieJar
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPCookieProcessor, HTTPRedirectHandler, Request
from urllib.error import HTTPError, URLError
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict


class Credentials(BaseModel):
    model_config = ConfigDict(extra='forbid')
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class AccountBridge:
    def __init__(self, origin):
        self.origin = origin.rstrip('/')
        parsed = urlsplit(self.origin)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname
                or parsed.username or parsed.password or parsed.path not in ('', '/')
                or parsed.query or parsed.fragment
                or (parsed.scheme == 'http' and parsed.hostname not in ('127.0.0.1', 'localhost', '::1'))):
            raise ValueError('Account server must be an HTTPS origin (HTTP allowed only on loopback).')
        self.lock = threading.RLock()
        self.clear()

    def clear(self):
        self.cookies = CookieJar()
        self.opener = build_opener(NoRedirect(), HTTPCookieProcessor(self.cookies))
        self.csrf = ''

    def call(self, path, body=None):
        headers = {'Accept': 'application/json', 'Origin': self.origin}
        if body is not None:
            headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': self.csrf})
        request = Request(self.origin+'/api/site/v1/'+path,
                          data=json.dumps(body).encode() if body is not None else None, headers=headers)
        try:
            with self.opener.open(request, timeout=20) as response:
                return json.loads(response.read(2*1024*1024))
        except HTTPError as exc:
            if exc.code == 401:
                self.clear()
            try:
                detail = json.loads(exc.read(8192)).get('detail', 'Ошибка сервера аккаунтов.')
            except (ValueError, AttributeError):
                detail = 'Ошибка сервера аккаунтов.'
            raise HTTPException(exc.code if exc.code in (400,401,403,409,422,429) else 502, detail) from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise HTTPException(503, 'Сервер аккаунтов недоступен. Локальная генерация доступна без входа.') from None


def account_router(root=None):
    config_root = Path(sys.executable).parent if getattr(sys, 'frozen', False) else root
    origin = os.environ.get('VFX_ACCOUNT_ORIGIN')
    if not origin and config_root:
        config_file = Path(config_root) / 'config' / 'desktop-license.json'
        if config_file.is_file():
            origin = json.loads(config_file.read_text(encoding='utf-8-sig')).get('server_url')
    bridge = AccountBridge(origin or 'http://127.0.0.1:8085')
    router = APIRouter(prefix='/api/v1/account')

    @router.get('')
    def status():
        with bridge.lock:
            if not bridge.csrf:
                return {'connected': False, 'server': bridge.origin}
            session = bridge.call('auth/session')
            account = bridge.call('account')
            # Do not expose cloud cookies, license keys, job lists or CSRF tokens.
            return {'connected': True, 'server': bridge.origin, 'user': {'email': session['user']['email']},
                    'plan': account.get('cloud_plan', {}).get('name'),
                    'licenses': [{'edition': row.get('edition'), 'status': row.get('status')}
                                 for row in account.get('licenses', [])]}

    @router.post('/login')
    def login(body: Credentials):
        with bridge.lock:
            bridge.clear()
            result = bridge.call('auth/login', body.model_dump())
            bridge.csrf = result['csrf_token']
            return status()

    @router.post('/logout')
    def logout():
        with bridge.lock:
            try:
                if bridge.csrf:
                    bridge.call('auth/logout', {})
            finally:
                bridge.clear()
            return {'connected': False, 'server': bridge.origin}

    return router

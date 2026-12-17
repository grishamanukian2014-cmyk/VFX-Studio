"""Small stdlib-only HTTP client used by the Blender add-on.

This module deliberately has no bpy import so its upload/error handling can be
tested with the normal Python runtime as well as from Blender's Python.
"""
from __future__ import annotations

import json
from http.client import HTTPConnection, HTTPSConnection
import mimetypes
from pathlib import Path
import re
from urllib.parse import urlsplit
import uuid


MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def download_result(base_url, ident, destination, token=''):
    """Download one generated movie to a new local file for the sequencer."""
    ident = uuid.UUID(ident).hex
    _, connection, parts = _endpoint(base_url, timeout=120)
    route = parts.path.rstrip('/') + '/api/v1/jobs/' + ident + '/result'
    created = False
    try:
        connection.request('GET', route, headers={'Authorization': 'Bearer '+token} if token else {})
        response = connection.getresponse()
        if response.status != 200:
            _read_json(response)
        count = 0
        with Path(destination).open('xb') as output:
            created = True
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > MAX_UPLOAD_BYTES:
                    raise VFXStudioError('Результат превышает 2 ГБ. Скачайте его из приложения.')
                output.write(block)
        if not count:
            raise VFXStudioError('Получен пустой результат генерации.')
    except Exception:
        if created:
            Path(destination).unlink(missing_ok=True)
        raise
    finally:
        connection.close()


class VFXStudioError(RuntimeError):
    pass


def _endpoint(base_url: str, timeout=30):
    value = base_url.strip().rstrip('/')
    parts = urlsplit(value)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise VFXStudioError('API URL должен начинаться с http:// или https://.')
    if parts.username or parts.password or parts.query or parts.fragment:
        raise VFXStudioError('API URL не должен содержать логин, пароль, query или fragment.')
    try:
        port = parts.port
    except ValueError as exc:
        raise VFXStudioError('API URL содержит неверный порт.') from exc
    hostname = parts.hostname
    if not hostname:
        raise VFXStudioError('API URL не содержит имени хоста.')
    connection = HTTPSConnection if parts.scheme == 'https' else HTTPConnection
    return value, connection(hostname, port=port, timeout=timeout), parts


def _read_json(response):
    payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise VFXStudioError('VFX Studio API вернул слишком большой ответ.')
    try:
        value = json.loads(payload.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        if 200 <= response.status < 300:
            raise VFXStudioError('VFX Studio API вернул некорректный JSON.')
        value = {}
    if response.status < 200 or response.status >= 300:
        detail = value.get('detail') if isinstance(value, dict) else None
        if isinstance(detail, list):
            detail = '; '.join(str(item.get('msg', item)) if isinstance(item, dict) else str(item) for item in detail)
        raise VFXStudioError(str(detail or f'VFX Studio API вернул HTTP {response.status}.'))
    if not isinstance(value, dict):
        raise VFXStudioError('VFX Studio API вернул неожиданный ответ.')
    return value


def request_json(base_url: str, route: str, value=None, token: str = '', method='POST', timeout=10):
    _, connection, parts = _endpoint(base_url, timeout=timeout)
    path = (parts.path.rstrip('/') if parts.path else '') + '/' + route.lstrip('/')
    token = token.strip()
    if '\r' in token or '\n' in token:
        raise VFXStudioError('API token содержит недопустимые символы.')
    headers = {'Accept': 'application/json'}
    payload = None if value is None else json.dumps(value, ensure_ascii=False).encode('utf-8')
    if payload is not None: headers['Content-Type'] = 'application/json'
    if token: headers['Authorization'] = 'Bearer ' + token
    try:
        connection.request(method, path, body=payload, headers=headers)
        return _read_json(connection.getresponse())
    except OSError as exc:
        raise VFXStudioError(f'Не удалось подключиться к VFX Studio: {exc}') from exc
    finally:
        connection.close()


def get_json(base_url: str, route: str, token: str = ''):
    return request_json(base_url, route, token=token, method='GET', timeout=10)


def upload_preview(base_url, session_id, payload, frame, kind, token=''):
    if kind not in ('viewport', 'render'):
        raise VFXStudioError('Недопустимый вид предпросмотра.')
    if not 0 < len(payload) <= 2 * 1024 * 1024:
        raise VFXStudioError('Предпросмотр должен быть меньше 2 МБ.')
    # Frame data is bounded to 2 MB; animation files use upload_file instead.
    boundary = '----VFXStudioPreview' + uuid.uuid4().hex
    fields = ''.join(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
                     for key, value in (('frame', int(frame)), ('kind', kind)))
    prefix = (fields + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="preview.png"\r\n'
              'Content-Type: image/png\r\n\r\n').encode('utf-8')
    body = prefix + payload + f'\r\n--{boundary}--\r\n'.encode('ascii')
    _, connection, parts = _endpoint(base_url, timeout=10)
    path = (parts.path.rstrip('/') if parts.path else '') + f'/api/v1/integrations/blender/sessions/{session_id}/frame'
    headers = {'Content-Type': f'multipart/form-data; boundary={boundary}', 'Accept': 'application/json'}
    token = token.strip()
    if '\r' in token or '\n' in token: raise VFXStudioError('API token содержит недопустимые символы.')
    if token: headers['Authorization'] = 'Bearer ' + token
    try:
        connection.request('POST', path, body=body, headers=headers)
        return _read_json(connection.getresponse())
    except OSError as exc:
        raise VFXStudioError(f'Не удалось отправить предпросмотр: {exc}') from exc
    finally:
        connection.close()


def upload_file(base_url: str, route: str, role: str, path: Path, token: str = '', chunk_size=1024 * 1024):
    path = Path(path)
    if not path.is_file():
        raise VFXStudioError(f'Файл не найден: {path}')
    size = path.stat().st_size
    if size <= 0: raise VFXStudioError('Нельзя отправить пустой файл.')
    if size > MAX_UPLOAD_BYTES: raise VFXStudioError('Файл больше лимита VFX Studio: 2 ГБ.')
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,31}', str(role or '')):
        raise VFXStudioError('Недопустимый тип материала.')
    if chunk_size < 1: raise VFXStudioError('Размер блока загрузки должен быть положительным.')
    filename = path.name.replace('"', '_').replace('\r', '_').replace('\n', '_')
    content_type = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
    boundary = '----VFXStudioBlender' + uuid.uuid4().hex
    prefix = (f'--{boundary}\r\nContent-Disposition: form-data; name="role"\r\n\r\n'
              f'{role}\r\n--{boundary}\r\nContent-Disposition: form-data; name="file"; '
              f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n').encode('utf-8')
    suffix = f'\r\n--{boundary}--\r\n'.encode('ascii')
    _, connection, parts = _endpoint(base_url, timeout=300)
    route = (parts.path.rstrip('/') if parts.path else '') + '/' + route.lstrip('/')
    headers = {
        'Content-Type': f'multipart/form-data; boundary={boundary}',
        'Content-Length': str(len(prefix) + size + len(suffix)),
        'Accept': 'application/json',
    }
    token = token.strip()
    if '\r' in token or '\n' in token:
        raise VFXStudioError('API token содержит недопустимые символы.')
    if token: headers['Authorization'] = 'Bearer ' + token
    try:
        connection.putrequest('POST', route)
        for key, value in headers.items():
            connection.putheader(key, value)
        connection.endheaders()
        connection.send(prefix)
        with path.open('rb') as stream:
            while chunk := stream.read(chunk_size):
                connection.send(chunk)
        connection.send(suffix)
        return _read_json(connection.getresponse())
    except (OSError, ValueError) as exc:
        raise VFXStudioError(f'Не удалось отправить файл в VFX Studio: {exc}') from exc
    finally:
        connection.close()

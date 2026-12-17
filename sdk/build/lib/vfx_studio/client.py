"""Synchronous stdlib client: no model packages are imported into your application."""
from contextlib import contextmanager
from http.client import HTTPException as HTTPTransportException
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import socket
import time
from typing import Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import uuid

from .errors import (APIError, AuthenticationRequired, InvalidRequest, JobCancelled,
    JobFailed, JobTimeout, LicenseRequired, ProtocolError, TransportError, ValidationError)
from .models import Asset, Job

_CHUNK = 1024 * 1024
_JSON_LIMIT = 2 * 1024 * 1024
_ID = re.compile(r'^[0-9a-f]{32}$')
_ROLES = frozenset({'source','mask','depth','edges','reference','end_frame','tracking'})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The desktop endpoints do not redirect. Never forward credentials or
        # turn a submitted generation into an unexpected request elsewhere.
        return None


def _identifier(value, *, role=None):
    if isinstance(value, (Asset, Job)):
        if role and isinstance(value,Job):
            raise InvalidRequest('Use an Asset or its managed ID, not a generation Job')
        if isinstance(value, Asset) and role and value.role != role:
            raise InvalidRequest(f'Expected a {role} asset, got {value.role}')
        value = value.id
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise InvalidRequest('Use an asset/job returned by this engine or its 32-character ID')
    return value


class VFXClient:
    """Connect to an already running desktop engine, normally on loopback.

    ``timeout`` limits each HTTP request. ``wait(timeout=...)`` separately limits
    waiting for a queued/running generation, and never cancels it implicitly.
    """
    def __init__(self, base_url='http://127.0.0.1:7866', *, token=None, timeout=60):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment or any(part in ('.','..') for part in parsed.path.split('/'))):
            raise InvalidRequest('base_url must be an HTTP(S) engine URL without credentials, query or fragment')
        if not isinstance(timeout, (int,float)) or isinstance(timeout,bool) or not math.isfinite(timeout) or timeout <= 0:
            raise InvalidRequest('HTTP timeout must be a positive finite number')
        if token is not None and (not isinstance(token,str) or not token or '\r' in token or '\n' in token):
            raise InvalidRequest('Use the raw API token without line breaks')
        self.base_url = base_url.rstrip('/')
        self.token, self.timeout = token, float(timeout)
        self._opener = build_opener(_NoRedirect())

    def __enter__(self): return self
    def __exit__(self, *args): return False

    def _error(self, response):
        try:
            data = response.read(_JSON_LIMIT+1)
            payload = json.loads(data) if len(data) <= _JSON_LIMIT else None
        except (ValueError,OSError):
            payload = None
        status = response.code
        detail = payload.get('detail') if isinstance(payload,dict) else None
        error = payload.get('error') if isinstance(payload,dict) else None
        code = error.get('code') if isinstance(error,dict) else None
        if detail is None and isinstance(error,dict): detail = error.get('message')
        if isinstance(detail,str): message=detail
        elif isinstance(detail,list):
            message='; '.join(str(item.get('msg','Invalid value')) if isinstance(item,dict) else str(item) for item in detail)
        elif isinstance(detail,dict): message=str(detail.get('message',detail))
        else: message=f'Engine request failed (HTTP {status})'
        kind = AuthenticationRequired if status==401 else LicenseRequired if status==402 else ValidationError if status in (400,422) else APIError
        return kind(status,message,code=code,detail=detail)

    @contextmanager
    def _open(self, path, *, method='GET', data=None, headers=None, timeout=None):
        values={'Accept':'application/json','User-Agent':'vfx-studio-client/0.1.0'}
        if self.token: values['Authorization']='Bearer '+self.token
        values.update(headers or {})
        request=Request(self.base_url+'/api/v1'+path,data=data,headers=values,method=method)
        try:
            with self._opener.open(request,timeout=self.timeout if timeout is None else timeout) as response:
                yield response
        except HTTPError as response:
            try: error=self._error(response)
            finally: response.close()
            raise error from None
        except (URLError,TimeoutError,socket.timeout,ConnectionError,HTTPTransportException) as exc:
            raise TransportError('Could not communicate with the VFX engine: '+str(getattr(exc,'reason',exc))) from exc

    def _json(self, path, *, method='GET', body=None, timeout=None, headers=None):
        headers=dict(headers or {})
        try:
            data=None if body is None else json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf-8')
        except (ValueError,TypeError) as exc:
            raise InvalidRequest('Request values must be JSON-compatible and finite') from exc
        if data is not None: headers['Content-Type']='application/json'
        with self._open(path,method=method,data=data,headers=headers,timeout=timeout) as response:
            payload=response.read(_JSON_LIMIT+1)
        if len(payload)>_JSON_LIMIT: raise ProtocolError('Engine JSON response exceeds 2 MB')
        try: return json.loads(payload)
        except (ValueError,UnicodeDecodeError) as exc: raise ProtocolError('Expected JSON from the engine API') from exc

    def health(self): return self._json('/health')
    def info(self): return self._json('/info')
    def queue(self): return self._json('/queue')

    def backends(self):
        result=self._json('/backends')
        if not isinstance(result,list): raise ProtocolError('Expected a list of backends')
        return result

    def upload(self, path, *, role='source'):
        """Stream a file to managed storage and return its server-assigned asset ID."""
        if role not in _ROLES: raise InvalidRequest('Unknown asset role: '+str(role))
        source=Path(path)
        boundary='vfxsdk'+uuid.uuid4().hex
        name=source.name.replace('"','_').replace('\\','_').replace('\r','_').replace('\n','_')
        content_type=mimetypes.guess_type(name)[0] or 'application/octet-stream'
        head=(f'--{boundary}\r\nContent-Disposition: form-data; name="role"\r\n\r\n{role}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: {content_type}\r\n\r\n').encode('utf-8')
        tail=f'\r\n--{boundary}--\r\n'.encode()
        with source.open('rb') as stream:
            size=os.fstat(stream.fileno()).st_size
            def chunks():
                yield head
                remaining=size
                while remaining:
                    chunk=stream.read(min(_CHUNK,remaining))
                    if not chunk: raise TransportError('The upload file changed or was truncated while reading')
                    remaining-=len(chunk)
                    yield chunk
                yield tail
            with self._open('/assets',method='POST',data=chunks(),headers={
                    'Content-Type':'multipart/form-data; boundary='+boundary,'Content-Length':str(len(head)+size+len(tail))}) as response:
                payload=response.read(_JSON_LIMIT+1)
        if len(payload)>_JSON_LIMIT: raise ProtocolError('Asset response exceeds 2 MB')
        try: result=json.loads(payload)
        except (ValueError,UnicodeDecodeError) as exc: raise ProtocolError('Expected asset JSON') from exc
        return Asset.from_dict(result)

    def generate(self, prompt, *, source=None, mask=None, depth=None, edges=None,
            references: Iterable[Asset | str]=(), end_frame=None, negative_prompt='',
            backend=None, steps=30, guidance=5, seed=-1, frames=81, fps=16,
            width=None, height=None, match_source=True, black_generates=True, options=None, idempotency_key=None):
        """Submit a real asynchronous job. No inference is performed inside this client."""
        if not isinstance(prompt,str) or not prompt.strip(): raise InvalidRequest('prompt must contain text')
        if depth is not None and edges is not None: raise InvalidRequest('Select depth or edges, not both')
        if source is not None and (depth is not None or edges is not None):
            raise InvalidRequest('Select source video or a depth/edges control stream')
        if mask is not None and source is None: raise InvalidRequest('A mask requires source video')
        if idempotency_key is not None and (not isinstance(idempotency_key,str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,128}',idempotency_key)):
            raise InvalidRequest('idempotency_key must contain 8..128 letters, numbers, underscores or hyphens')
        refs=[_identifier(value,role='reference') for value in references]
        if len(refs)>8: raise InvalidRequest('At most eight reference images are supported')
        inputs={'source':_identifier(source,role='source') if source is not None else None,
            'mask':_identifier(mask,role='mask') if mask is not None else None,
            'references':refs,'end_frame':_identifier(end_frame,role='end_frame') if end_frame is not None else None,
            'controls':{role:_identifier(value,role=role) for role,value in (('depth',depth),('edges',edges)) if value is not None}}
        body={'prompt':prompt,'negative_prompt':negative_prompt,'inputs':inputs,'steps':steps,'guidance':guidance,
            'seed':seed,'frames':frames,'fps':fps,'match_source':match_source,'black_generates':black_generates,'options':options or {}}
        for key,value in (('backend',backend),('width',width),('height',height)):
            if value is not None: body[key]=value
        headers={'Idempotency-Key':idempotency_key} if idempotency_key is not None else None
        return Job.from_dict(self._json('/jobs',method='POST',body=body,headers=headers))

    def get_job(self, job): return Job.from_dict(self._json('/jobs/'+_identifier(job)))

    def jobs(self):
        result=self._json('/jobs')
        if not isinstance(result,list): raise ProtocolError('Expected a list of generations')
        return [Job.from_dict(value) for value in result]

    def cancel(self, job):
        return Job.from_dict(self._json('/jobs/'+_identifier(job)+'/cancel',method='POST',body={}))

    def resume(self, job):
        return Job.from_dict(self._json('/jobs/'+_identifier(job)+'/resume',method='POST',body={}))

    def wait(self, job, *, poll_interval=1, timeout=None, on_progress: Callable[[Job],None] | None=None):
        """Wait for completion; timeout does not cancel the server job."""
        if not isinstance(poll_interval,(int,float)) or isinstance(poll_interval,bool) or not math.isfinite(poll_interval) or poll_interval<=0:
            raise InvalidRequest('poll_interval must be a positive finite number')
        if timeout is not None and (not isinstance(timeout,(int,float)) or isinstance(timeout,bool) or not math.isfinite(timeout) or timeout<0):
            raise InvalidRequest('wait timeout must be a non-negative finite number or None')
        ident=_identifier(job)
        deadline=None if timeout is None else time.monotonic()+timeout
        previous=None
        current=job if isinstance(job,Job) else Job(ident,'unknown')
        while True:
            if deadline is not None and time.monotonic()>=deadline: raise JobTimeout(current)
            remaining=None if deadline is None else max(.001,deadline-time.monotonic())
            try:
                current=Job.from_dict(self._json('/jobs/'+ident,timeout=min(self.timeout,remaining) if remaining is not None else None))
            except TransportError:
                if deadline is not None and time.monotonic()>=deadline: raise JobTimeout(current) from None
                raise
            marker=(current.status,current.stage,current.progress,current.queue_position)
            if on_progress and marker!=previous: on_progress(current)
            previous=marker
            if current.status=='completed': return current
            if current.status=='failed': raise JobFailed(current)
            if current.status=='cancelled': raise JobCancelled(current)
            remaining=None if deadline is None else deadline-time.monotonic()
            if remaining is not None and remaining<=0: raise JobTimeout(current)
            time.sleep(poll_interval if remaining is None else min(poll_interval,remaining))

    def download(self, job, destination, *, overwrite=False):
        """Stream the finished MP4 to a temporary sibling, then publish atomically."""
        ident=_identifier(job)
        target=Path(destination).expanduser().resolve()
        if target.exists() and not overwrite: raise FileExistsError(str(target))
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name('.'+target.name+'.'+uuid.uuid4().hex+'.part')
        owns_partial=False
        try:
            with self._open('/jobs/'+ident+'/result',headers={'Accept':'video/mp4'}) as response:
                expected=response.headers.get('Content-Length')
                count=0
                with temporary.open('xb') as output:
                    owns_partial=True
                    while chunk:=response.read(_CHUNK):
                        output.write(chunk);count+=len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if expected is not None:
                    try: valid_length=int(expected)==count
                    except ValueError: valid_length=False
                    if not valid_length: raise TransportError('The downloaded stream length does not match the response')
            if overwrite: os.replace(temporary,target)
            elif os.name=='nt': os.rename(temporary,target)  # Windows rename fails if target exists.
            else:
                os.link(temporary,target)  # Exclusive publication; never replaces another process's file.
                temporary.unlink()
            return target
        finally:
            if owns_partial:
                temporary.unlink(missing_ok=True)

"""Opt-in local Ollama daemon lifecycle; never installs or downloads models.

Existing daemons are reused without claiming their data paths or ownership.
Only a child launched by this object may be stopped by ``close``. All changed
environment variables belong to the child, not the Studio or user's process.
"""
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .planners import PlannerUnavailable


class OllamaRuntime:
    def __init__(self, settings):
        self.settings = dict(settings or {})
        endpoint = self.settings.get('base_url','http://127.0.0.1:11434')
        if not isinstance(endpoint,str) or len(endpoint)>2048 or any(ord(char)<32 for char in endpoint):
            raise ValueError('Invalid Ollama endpoint')
        self.endpoint = endpoint.rstrip('/')
        parsed = urllib.parse.urlsplit(self.endpoint)
        try: port = parsed.port
        except ValueError as error: raise ValueError('Invalid Ollama endpoint port') from error
        if (parsed.scheme not in ('http','https') or parsed.hostname not in ('127.0.0.1','localhost','::1')
                or parsed.username or parsed.password or parsed.path not in ('','/')
                or parsed.query or parsed.fragment):
            raise ValueError('Ollama runtime requires a loopback endpoint without path or credentials.')
        if port is not None and port<1: raise ValueError('Invalid Ollama endpoint port')
        self.auto_start = self.settings.get('auto_start',False)
        if type(self.auto_start) is not bool: raise ValueError('Ollama auto_start must be a boolean')
        if self.auto_start and parsed.scheme!='http':
            raise ValueError('Automatic Ollama startup requires a local HTTP endpoint.')
        self._bind = ('[::1]' if parsed.hostname=='::1' else '127.0.0.1')+':'+str(port or (443 if parsed.scheme=='https' else 80))
        timeout = self.settings.get('startup_timeout_seconds',30)
        if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not 1<=timeout<=30:
            raise ValueError('Ollama startup timeout must be between1 and30 seconds')
        self.timeout = float(timeout)
        self.binary = self._path('runtime_exe','D:/AI/Ollama/ollama.exe')
        self.models = self._path('models_dir','D:/AI/Models/Ollama')
        self.home = self._path('home_dir',self.binary.parent/'home')
        self.temp = self._path('temp_dir',self.binary.parent/'temp')
        self.logs = self._path('log_dir',self.binary.parent/'logs')
        self._lock = threading.Lock()
        self._process = None
        self._streams = []
        self._closed = False

    def _path(self,name,default):
        value = self.settings.get(name,default)
        if not isinstance(value,(str,os.PathLike)) or not str(value):
            raise ValueError('Invalid Ollama path: '+name)
        path = Path(value)
        # An HTTP-only coordinator does not execute or inspect these paths.
        # Keep Windows desktop defaults inert on POSIX service hosts.
        if not self.auto_start: return path
        path = path.expanduser()
        if not path.is_absolute(): raise ValueError('Ollama paths must be absolute: '+name)
        return path.resolve()

    def _probe(self,timeout=2):
        """Read the real version endpoint, bounded and without an HTTP proxy."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(self.endpoint+'/api/version',headers={'Accept':'application/json'})
        try:
            with opener.open(request,timeout=min(2,timeout)) as response:
                raw = response.read(4097)
            if len(raw)>4096: return None
            value = json.loads(raw.decode('utf-8'))
            version = value.get('version') if isinstance(value,dict) else None
            return version if isinstance(version,str) and 0<len(version)<=128 else None
        except (OSError,ValueError,UnicodeError,urllib.error.URLError) as error:
            if isinstance(error,urllib.error.HTTPError): error.close()
            return None

    def _tags_ready(self,timeout=2):
        """GPU discovery may finish after /api/version starts responding."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(self.endpoint+'/api/tags',headers={'Accept':'application/json'})
        try:
            with opener.open(request,timeout=min(2,timeout)) as response:
                raw = response.read(2*1024**2+1)
            if len(raw)>2*1024**2: return False
            value = json.loads(raw.decode('utf-8'))
            models = value.get('models') if isinstance(value,dict) else None
            return isinstance(models,list) and all(isinstance(item,dict) and
                isinstance(item.get('name'),str) and bool(item['name']) for item in models)
        except (OSError,ValueError,UnicodeError,urllib.error.URLError) as error:
            if isinstance(error,urllib.error.HTTPError): error.close()
            return False

    def _info(self,version,*,ready=False):
        owned = self._process is not None and self._process.poll() is None
        value = {'running':version is not None,'ready':ready,'owned':owned,'endpoint':self.endpoint,'version':version,
                 'path_verification':'owned_child_environment' if owned else 'unknown'}
        if owned:
            value.update(pid=self._process.pid,models_dir=str(self.models),home_dir=str(self.home),
                         temp_dir=str(self.temp),log_dir=str(self.logs))
        return value

    def _environment(self):
        local = self.home/'AppData'/'Local'
        roaming = self.home/'AppData'/'Roaming'
        cuda = self.temp/'cuda-cache'
        for folder in (self.models,self.home,self.temp,self.logs,local,roaming,cuda):
            folder.mkdir(parents=True,exist_ok=True)
        return dict(os.environ,OLLAMA_MODELS=str(self.models),OLLAMA_HOST=self._bind,
            OLLAMA_NO_CLOUD='1',OLLAMA_MAX_LOADED_MODELS='1',OLLAMA_NUM_PARALLEL='1',
            USERPROFILE=str(self.home),HOME=str(self.home),LOCALAPPDATA=str(local),APPDATA=str(roaming),
            TEMP=str(self.temp),TMP=str(self.temp),CUDA_CACHE_PATH=str(cuda))

    def _stop_owned(self):
        process,self._process = self._process,None
        stopped = False
        try:
            if process is not None and process.poll() is None:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                stopped = True
        finally:
            for stream in self._streams: stream.close()
            self._streams = []
        return {'stopped':stopped,'owned':process is not None}

    def ensure_running(self):
        with self._lock:
            if self._closed: raise PlannerUnavailable('Ollama runtime lifecycle is already closed.')
            if self._process is not None and self._process.poll() is not None: self._stop_owned()
            version = self._probe()
            # A responding version endpoint proves an existing daemon, even
            # while its model discovery is not yet ready. Never spawn another.
            if version is not None: return self._info(version,ready=self._tags_ready())
            if not self.auto_start:
                return dict(self._info(None),error='Local Ollama is unavailable; automatic startup is disabled.')
            if self._process is not None:
                raise PlannerUnavailable('The owned Ollama daemon is running but not responding; no duplicate was started.')
            if not self.binary.is_file():
                raise PlannerUnavailable('Installed Ollama runtime is missing: '+str(self.binary)+'. No download was attempted.')
            try:
                environment = self._environment()
                for name in ('server.out.log','server.err.log'):
                    self._streams.append((self.logs/name).open('ab',buffering=0))
                self._process = subprocess.Popen([str(self.binary),'serve'],cwd=str(self.binary.parent),env=environment,
                    stdin=subprocess.DEVNULL,stdout=self._streams[0],stderr=self._streams[1],shell=False,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                deadline = time.monotonic()+self.timeout
                while True:
                    if self._process.poll() is not None:
                        raise PlannerUnavailable('Ollama exited during startup; inspect '+str(self.logs))
                    remaining = deadline-time.monotonic()
                    if remaining<=0: raise PlannerUnavailable('Ollama startup timed out; inspect '+str(self.logs))
                    version = self._probe(timeout=min(2,remaining))
                    remaining = deadline-time.monotonic()
                    if remaining<=0: raise PlannerUnavailable('Ollama startup timed out; inspect '+str(self.logs))
                    if version is not None and self._tags_ready(timeout=min(2,remaining)):
                        return self._info(version,ready=True)
                    remaining = deadline-time.monotonic()
                    if remaining>0: time.sleep(min(.2,remaining))
            except BaseException as error:
                self._stop_owned()
                if isinstance(error,PlannerUnavailable): raise
                if not isinstance(error,Exception): raise
                raise PlannerUnavailable('Cannot start the installed local Ollama runtime: '+str(error)) from error

    def close(self):
        with self._lock:
            self._closed = True
            return self._stop_owned()

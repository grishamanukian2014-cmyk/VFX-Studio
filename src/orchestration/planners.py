"""Real local Ollama planner protocol and an explicit unconfigured state.

No model installation/download, shell execution or synthetic AI fallback. The
HTTP protocol is tested separately from model inference. Production calls use
the selected installed model and release it before returning a generation plan.
"""
from copy import deepcopy
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol

from .compiler import ManualPlanner, ConditioningCompiler, PlanValidationError, resolve_shot
from .planning import DirectorPlanningMixin


class PlannerUnavailable(ValueError):
    code = 'planner_unavailable'


class PlannerReleaseFailed(PlannerUnavailable):
    """The selected LLM may still be resident; generation must stay blocked."""
    code = 'planner_release_failed'
    requires_release = True

    def __init__(self, model, message):
        self.model = model
        super().__init__(message)


class Planner(Protocol):
    def status(self) -> dict: ...
    def build(self, document, shot_id, *, scene_revision, backend, capabilities, settings=None, assets=None) -> dict: ...


class UnconfiguredAIPlanner:
    def status(self):
        return {'provider':None,'available':False,'configured':False,'ai':True,
                'error':'No actual AI provider is configured.'}

    def build(self, *args, **kwargs):
        raise PlannerUnavailable('Configure a real AI provider; a manual plan is not AI inference.')


class OllamaPlanner(DirectorPlanningMixin):
    def __init__(self, base_url='http://127.0.0.1:11434', model='', timeout_seconds=120,
                 *, context_tokens=16384, output_tokens=2048, thinking=False):
        parsed = urllib.parse.urlsplit(base_url)
        if (parsed.scheme not in ('http','https') or parsed.hostname not in ('127.0.0.1','localhost','::1')
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ('','/')):
            raise ValueError('Ollama must use a local loopback HTTP endpoint without a path or credentials.')
        try: parsed.port
        except ValueError: raise ValueError('Invalid Ollama endpoint port') from None
        if not isinstance(model,str) or len(model)>256 or any(ord(value)<32 for value in model):
            raise ValueError('Invalid Ollama model name')
        if isinstance(timeout_seconds,bool) or not isinstance(timeout_seconds,(int,float)) or not 1<=timeout_seconds<=600:
            raise ValueError('Ollama timeout must be between 1 and 600 seconds')
        if type(context_tokens) is not int or not 2048<=context_tokens<=131072:
            raise ValueError('Ollama context_tokens must be an integer from 2048 to 131072')
        if type(output_tokens) is not int or not 128<=output_tokens<=min(8192,context_tokens-1024):
            raise ValueError('Ollama output_tokens exceeds the allowed context/output budget')
        self.base_url,self.model,self.timeout_seconds = base_url.rstrip('/'),model,timeout_seconds
        self.context_tokens,self.output_tokens = context_tokens,output_tokens
        if thinking is not None and type(thinking) is not bool:
            raise ValueError('thinking must be true, false or null')
        self.thinking = thinking

    def _request(self, path, payload=None):
        data = json.dumps(payload,ensure_ascii=False,allow_nan=False).encode() if payload is not None else None
        request = urllib.request.Request(self.base_url+path,data=data,
            headers={'Accept':'application/json','Content-Type':'application/json'},
            method='POST' if data is not None else 'GET')
        # Do not inherit HTTP_PROXY for the local model daemon.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            timeout = min(self.timeout_seconds,5) if path == '/api/tags' else self.timeout_seconds
            with opener.open(request,timeout=timeout) as response:
                raw = response.read(2*1024**2+1)
            if len(raw)>2*1024**2: raise PlannerUnavailable('Ollama response exceeds 2 MiB')
            value = json.loads(raw.decode('utf-8'),parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
            if not isinstance(value,dict): raise ValueError('Expected a JSON object')
            if value.get('error'): raise PlannerUnavailable('Ollama: '+str(value['error'])[:1000])
            return value
        except PlannerUnavailable: raise
        except (OSError,ValueError,UnicodeError,urllib.error.URLError) as error:
            # HTTPError owns the failed response/socket. Successful responses
            # already close via the context manager above.
            if isinstance(error,urllib.error.HTTPError): error.close()
            raise PlannerUnavailable('Cannot use the local Ollama service: '+str(error)[:1000]) from error

    def list_models(self):
        response = self._request('/api/tags')
        models = response.get('models')
        if not isinstance(models,list): raise PlannerUnavailable('Ollama returned no valid installed-model list')
        result = []
        for value in models[:1000]:
            if not isinstance(value,dict) or not isinstance(value.get('name'),str):
                raise PlannerUnavailable('Ollama returned an invalid model descriptor')
            result.append({name:value[name] for name in ('name','model','size','digest','modified_at','details') if name in value})
        return result

    def status(self):
        result = {'provider':'ollama','ai':True,'model':self.model,'configured':bool(self.model),
                  'available':False,'service_available':False,'models':[],'error':None,
                  'context_tokens':self.context_tokens,'output_tokens':self.output_tokens}
        try:
            result['models'] = self.list_models()
            result['service_available'] = True
            names = {value['name'] for value in result['models']}
            result['available'] = self.model in names
            if not self.model: result['error'] = 'Select an installed Ollama model; no model was selected automatically.'
            elif not result['available']: result['error'] = 'The selected Ollama model is not installed.'
        except PlannerUnavailable as error: result['error'] = str(error)
        return result

    def unload(self):
        if not self.model: return {'unloaded':False,'reason':'No model selected'}
        response = self._request('/api/generate',{'model':self.model,'keep_alive':0,'stream':False})
        if response.get('done') is not True:
            raise PlannerUnavailable('Ollama did not confirm completion of model unload')
        return {'unloaded':True,'model':self.model}


"""Real HTTP boundary tests with a TEST-only daemon; never AI inference.

These responses exercise validation, failure cleanup and budgets. They provide
no evidence about an actual installed language model's reasoning or quality.
"""
from contextlib import contextmanager
from copy import deepcopy
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from orchestration import OllamaPlanner, PlannerReleaseFailed, PlanValidationError, PlannerUnavailable
from models.vace_skyreels.plugin import VaceSkyreelsPlugin
from world import normalize_document
from world import WorldStore
from core.assets import AssetStore
from composition import create_registry
from orchestration.service import DirectorService, CoordinatorBusy

HERO,SHOT = '1'*32,'2'*32
MODEL = 'transport-fixture-only:1'


def document():
    return normalize_document({'title':'A director project','script':'The hero lost the sword in scene three.',
        'entities':[{'id':HERO,'name':'Hero','kind':'character','properties':{'cloak':'blue'}}],
        'facts':[{'entity_id':HERO,'property':'sword','value':False,'source':'director','story_from':3}],
        'shots':[{'id':SHOT,'title':'Afterwards','story_time':4,'brief':'The hero walks.',
                  'entity_ids':[HERO],'conditioning':'none'}]})


@contextmanager
def daemon(**overrides):
    state = {'calls':[], 'unload_fails':False,'chat_fails':False,'done_reason':'stop',
             'candidate':{'brief':'The hero walks in a blue cloak without a sword.',
                          'visual_prompt':'A blue-cloaked hero walks along a quiet street, empty-handed and without a sword. Soft moonlight, static camera.',
                          'negative_prompt':'','entity_ids':[HERO],'conditioning':'none',
                          'explanation':'Use current confirmed state.',
                          'missing_information':[],'preparations':[],'output_step':None}}
    state.update(overrides)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send(self,value,status=200):
            data=json.dumps(value).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            state['calls'].append((self.path,None))
            self.send({'models':[{'name':MODEL,'size':1}]})
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            state['calls'].append((self.path,payload))
            if self.path=='/api/generate':
                if state.get('unload_started'):
                    state['unload_started'].set(); state['unload_release'].wait(5)
                self.send({'error':'TEST-only unload failure'},500) if state['unload_fails'] else self.send({'done':True})
            elif state['chat_fails']:
                self.send({'error':'TEST-only chat failure'},500)
            else:
                if state.get('chat_started'):
                    state['chat_started'].set(); state['chat_release'].wait(5)
                self.send({'done':True,'done_reason':state['done_reason'],'model':MODEL,
                    'message':{'content':state.get('raw_content',json.dumps(state['candidate']))}})
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try: yield state,f'http://127.0.0.1:{server.server_port}'
    finally:
        for name in ('chat_release','unload_release'):
            if state.get(name): state[name].set()
        server.shutdown(); server.server_close(); thread.join(3)


def build(planner,source=None):
    return planner.build(source or document(),SHOT,scene_revision='r1',backend='vace',
        capabilities=VaceSkyreelsPlugin().describe(),assets={})


class OllamaReliabilityTests(unittest.TestCase):
    def test_explicit_context_output_limits_and_no_claim_of_exact_token_coverage(self):
        with daemon() as (state,url):
            value=document(); original=deepcopy(value)
            result=build(OllamaPlanner(url,MODEL,5),value)
            chat=next(body for path,body in state['calls'] if path=='/api/chat')
            self.assertEqual(chat['options']['num_ctx'],16384)
            self.assertEqual(chat['options']['num_predict'],2048)
            self.assertEqual(result['context_budget']['status'],'requested_not_verified')
            self.assertEqual(value,original)
            self.assertIn('sword: false',result['spec']['prompt'])

    def test_unicode_context_rejected_before_chat_without_silent_cutting(self):
        with daemon() as (state,url):
            value=document(); value['script']='ё'*2400
            with self.assertRaises(PlanValidationError) as caught: build(OllamaPlanner(url,MODEL,5,context_tokens=8192),value)
            self.assertEqual(caught.exception.code,'planner_context_budget_exceeded')
            self.assertFalse(any(path=='/api/chat' for path,_ in state['calls']))
            # A larger explicitly configured context is possible for another machine/model.
            state['calls'].clear()
            result=build(OllamaPlanner(url,MODEL,5,context_tokens=16384),value)
            self.assertEqual(result['context_budget']['requested_context_tokens'],16384)

    def test_unload_failure_is_typed_and_carries_the_model_for_recovery(self):
        with daemon(unload_fails=True) as (state,url):
            with self.assertRaises(PlannerReleaseFailed) as caught: build(OllamaPlanner(url,MODEL,5))
            self.assertTrue(caught.exception.requires_release)
            self.assertEqual(caught.exception.model,MODEL)
            self.assertIsInstance(caught.exception.__cause__,PlannerUnavailable)
            self.assertEqual(state['calls'][-1][0],'/api/generate')

    def test_chat_and_unload_failure_preserve_failure_and_do_not_return_a_plan(self):
        with daemon(chat_fails=True,unload_fails=True) as (_,url):
            with self.assertRaises(PlannerReleaseFailed) as caught: build(OllamaPlanner(url,MODEL,5))
            self.assertIsInstance(caught.exception.__cause__,PlannerUnavailable)
            self.assertTrue(caught.exception.requires_release)

    def test_valid_json_at_output_length_stop_is_not_accepted(self):
        with daemon(done_reason='length') as (state,url):
            with self.assertRaises(PlanValidationError) as caught: build(OllamaPlanner(url,MODEL,5))
            self.assertEqual(caught.exception.code,'ai_output_budget_exceeded')
            self.assertEqual(state['calls'][-1][0],'/api/generate')

    def test_invalid_response_still_releases_the_selected_model(self):
        with daemon(raw_content='{"brief":') as (state,url):
            with self.assertRaises(PlanValidationError) as caught: build(OllamaPlanner(url,MODEL,5))
            self.assertEqual(caught.exception.code,'invalid_ai_plan')
            self.assertEqual(state['calls'][-1][0],'/api/generate')


class OllamaServiceLeaseTests(unittest.IsolatedAsyncioTestCase):
    def service(self,folder,url):
        store=WorldStore(folder)
        revision=store.create_project(document())
        config=SimpleNamespace(default_backend='vace',python=Path(sys.executable),
            coordinator={'base_url':url,'model':MODEL,'timeout_seconds':5},
            backends={'vace':{'provider':'vace_skyreels',
                             'config':{'checkpoint':str(folder/'missing.safetensors'),
                                       'components':str(folder/'missing-components')}}})
        service=DirectorService(store,config,create_registry(),AssetStore(folder),
                                SimpleNamespace(has_pending=False))
        return service,store,revision

    async def test_disconnected_waiter_does_not_release_lease_before_real_http_and_unload_finish(self):
        events={name:threading.Event() for name in ('chat_started','chat_release','unload_started','unload_release')}
        with tempfile.TemporaryDirectory() as directory, daemon(**events) as (_,url):
            service,store,revision=self.service(Path(directory),url)
            task=asyncio.create_task(service.prepare(revision['project_id'],revision['id'],SHOT,
                                                    planner='ollama',model=MODEL))
            self.assertTrue(await asyncio.to_thread(events['chat_started'].wait,3))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError): await task
            self.assertTrue(service.ai_busy)
            with self.assertRaises(CoordinatorBusy):
                await service.prepare(revision['project_id'],revision['id'],SHOT,planner='manual')
            events['chat_release'].set()
            self.assertTrue(await asyncio.to_thread(events['unload_started'].wait,3))
            self.assertTrue(service.ai_busy)
            events['unload_release'].set()
            await asyncio.wait_for(asyncio.shield(service._ai_task),3)
            self.assertFalse(service.ai_busy)
            self.assertEqual(store.plans(revision['project_id']),[])
            await service.close()

    async def test_failed_release_latches_until_explicit_successful_retry(self):
        with tempfile.TemporaryDirectory() as directory, daemon(unload_fails=True) as (state,url):
            service,store,revision=self.service(Path(directory),url)
            with self.assertRaises(PlannerReleaseFailed):
                await service.prepare(revision['project_id'],revision['id'],SHOT,planner='ollama',model=MODEL)
            self.assertTrue(service.ai_busy)
            self.assertEqual(store.plans(revision['project_id']),[])
            with self.assertRaises(CoordinatorBusy):
                await service.execute(revision['project_id'],'0'*32)
            state['unload_fails']=False
            released=await service.release()
            self.assertTrue(released['released'])
            self.assertFalse(service.ai_busy)
            await service.close()


if __name__=='__main__': unittest.main()

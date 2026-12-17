"""Real coordination/CPU media integration with explicitly TEST-only LLM replies.

No Ollama model or VACE inference is run here. SQLite, managed file hashing,
OpenCV/FFmpeg preprocessing and the local HTTP transport are real.
"""
import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from api import JobRequest
from core.assets import AssetStore
from core.configuration import EngineConfig
from core.edge_jobs import EdgeJobs
from core.edit_jobs import EditJobs
from core.jobs import JobService
from core.media import VideoStreamWriter
from core.model_adapter import Frame
from core.registry import BackendRegistry
from orchestration import PlanValidationError
from orchestration.service import CoordinatorBusy,DirectorService
from world import WorldStore
from test_ai_preparation_planning import SOURCE,proposal,source_document
from test_director_service import MetadataOnlyPlugin,NoInferenceExecutor
from test_ollama_reliability import daemon,MODEL,SHOT,document


class AiToolServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.folder=Path(self.temp.name)
        self.assets=AssetStore(self.folder)
        self.store=WorldStore(self.folder)
        self.registry=BackendRegistry()
        self.plugin=MetadataOnlyPlugin()
        self.registry.register('test-only',self.plugin)
        self.config=EngineConfig(self.folder,Path(sys.executable),'fixture',
            {'fixture':{'provider':'test-only','config':{}}},{},coordinator={'auto_start':False})
        self.executor=NoInferenceExecutor()
        self.jobs=JobService(self.config,self.registry,self.executor)
        self.edges=EdgeJobs(self.folder,self.assets)
        self.edits=EditJobs(self.folder,self.assets,self.jobs)
        self.service=DirectorService(self.store,self.config,self.registry,self.assets,self.jobs,
            validate_spec=lambda spec:JobRequest.model_validate(spec).model_dump(),
            edge_jobs=self.edges,edit_jobs=self.edits)
        self.path=self.assets.folder/(SOURCE+'.mp4')
        self.write_source()
        self.assets.add(self.assets.inspect(SOURCE,self.path,'TEST analytic source.mp4','source'))
        self.revision=self.store.create_project(source_document())
        self.project=self.revision['project_id']

    def write_source(self,reverse=False):
        with VideoStreamWriter(self.path,32,48,10) as writer:
            for index in range(5):
                image=np.zeros((48,32,3),dtype='uint8')
                image[8:35,5+index:22+index]=220 if not reverse else 90
                if reverse: image[2:6,2:20]=255
                writer.append(Frame(32,48,image.tobytes()))

    async def asyncTearDown(self):
        await self.service.close()
        await self.edges.close()
        await self.edits.close()
        await self.jobs.close()
        for attempt in range(20):
            try: self.temp.cleanup(); break
            except OSError as error:
                if getattr(error,'winerror',None)!=145 or attempt==19: raise
                await asyncio.sleep(.05)

    def configure(self,url):
        self.config.coordinator.update(base_url=url,model=MODEL,timeout_seconds=5,
                                       context_tokens=16384,thinking=False)

    @staticmethod
    def canny_proposal():
        return proposal(conditioning='edges',output_step='edges',preparations=[
            {'id':'edges','tool':'canny.video','source':SOURCE,'settings':{'low':50,'high':150},
             'reason':'TEST protocol: the director explicitly requested contours.'}])

    async def prepare(self):
        return await self.service.prepare(self.project,self.revision['id'],SHOT,
            planner='ollama',model=MODEL,
            settings={'width':270,'height':481,'frames':81,'steps':1,'seed':42,'match_source':True})

    async def test_actual_canny_trace_is_saved_with_derived_and_original_file_dependencies(self):
        before=deepcopy(self.revision['document'])
        with daemon(candidate=self.canny_proposal()) as (state,url):
            self.configure(url)
            record=await self.prepare()
        plan=record['plan']
        trace=plan['preparations'][0]
        ident=trace['asset_id']
        self.assertEqual(trace['status'],'completed')
        self.assertEqual(trace['tool'],'canny.video')
        self.assertEqual(trace['source_id'],SOURCE)
        self.assertEqual(self.edges.jobs[trace['job_id']]['status'],'completed')
        self.assertEqual(plan['preparation_dependency_ids'],[SOURCE])
        self.assertEqual(set(plan['input_fingerprints']),{SOURCE,ident})
        self.assertEqual(plan['spec']['inputs']['controls'],{'edges':ident})
        self.assertIsNone(plan['spec']['inputs'].get('source'))
        self.assertEqual((plan['spec']['width'],plan['spec']['height'],plan['spec']['frames'],plan['spec']['fps']),
                         (32,48,5,10))
        stored=self.assets.items[ident]
        self.assertEqual(stored['provenance']['source_id'],SOURCE)
        self.assertEqual(stored['provenance']['settings']['low'],50)
        self.assertEqual(stored['provenance']['settings']['high'],150)
        capture=cv2.VideoCapture(stored['path'])
        try:
            ok,image=capture.read()
            self.assertTrue(ok)
            self.assertEqual(image.shape,(48,32,3))
            self.assertGreater(int(image.max()),0)
        finally: capture.release()
        self.assertEqual(self.store.get_revision(self.project)['document'],before)
        self.assertEqual(state['calls'][-1][0],'/api/generate')
        self.assertFalse(self.service.ai_busy)
        self.assertEqual(self.executor.calls,[])

    async def test_original_source_changes_invalidate_plan_even_if_derived_control_is_unchanged(self):
        with daemon(candidate=self.canny_proposal()) as (_,url):
            self.configure(url)
            record=await self.prepare()
        derived=record['plan']['spec']['inputs']['controls']['edges']
        original_derived=Path(self.assets.items[derived]['path']).read_bytes()
        self.write_source(reverse=True)
        self.assertEqual(Path(self.assets.items[derived]['path']).read_bytes(),original_derived)
        with self.assertRaisesRegex(ValueError,'Материалы изменились'):
            await self.service.execute(self.project,record['id'])
        self.assertEqual(self.jobs.list(),[])
        self.assertEqual(self.executor.calls,[])

    async def test_real_cpu_tool_failure_preserves_failed_job_but_never_a_ready_plan(self):
        with daemon(candidate=self.canny_proposal()) as (state,url),patch(
                'core.edge_jobs.process_video',side_effect=RuntimeError('TEST CPU processing failure')):
            self.configure(url)
            with self.assertRaises(PlanValidationError) as caught: await self.prepare()
        self.assertEqual(caught.exception.code,'preparation_failed')
        self.assertEqual(caught.exception.issues[0]['status'],'failed')
        self.assertIn('TEST CPU processing failure',caught.exception.issues[0]['error'])
        self.assertEqual(len(self.edges.jobs),1)
        self.assertEqual(next(iter(self.edges.jobs.values()))['status'],'failed')
        self.assertEqual(self.store.plans(self.project),[])
        self.assertEqual(set(self.assets.items),{SOURCE})
        self.assertEqual(state['calls'][-1][0],'/api/generate')
        self.assertFalse(self.service.ai_busy)
        self.assertEqual(self.jobs.list(),[])

    async def test_disconnected_prepare_keeps_lease_through_actual_cpu_thread_completion(self):
        from core.edges import process_video
        started,release=threading.Event(),threading.Event()
        def held_processing(*args,**kwargs):
            started.set()
            if not release.wait(8): raise TimeoutError('TEST CPU release gate timeout')
            return process_video(*args,**kwargs)
        with daemon(candidate=self.canny_proposal()) as (_,url),patch('core.edge_jobs.process_video',held_processing):
            self.configure(url)
            request=asyncio.create_task(self.prepare())
            try:
                self.assertTrue(await asyncio.to_thread(started.wait,4))
                request.cancel()
                with self.assertRaises(asyncio.CancelledError): await request
                self.assertTrue(self.service.ai_busy)
                with self.assertRaises(CoordinatorBusy):
                    await self.service.prepare(self.project,self.revision['id'],SHOT,planner='manual')
                self.assertEqual(self.store.plans(self.project),[])
                self.assertFalse(self.edges.task.done())
            finally: release.set()
            await asyncio.wait_for(asyncio.shield(self.service._ai_task),5)
            self.assertFalse(self.service.ai_busy)
            self.assertTrue(self.edges.task.done())
            self.assertEqual(next(iter(self.edges.jobs.values()))['status'],'completed')
            self.assertEqual(self.store.plans(self.project),[])
            self.assertEqual(self.executor.calls,[])

    async def test_native_budget_hook_is_rechecked_after_real_http_prompt_repair(self):
        # The numerical hook is TEST-only. The rewrite still uses the actual
        # HTTP transport and the normal Ollama request/release state machine.
        self.revision=self.store.create_project(document())
        self.project=self.revision['project_id']
        calls=[]
        with daemon(candidate=proposal()) as (state,url):
            self.configure(url)
            def probe(prompt,config,python,*,negative_prompt=''):
                calls.append((prompt,negative_prompt))
                if len(calls)==1:
                    state['candidate']={'visual_prompt':'A blue-cloaked traveler walks empty-handed.',
                                        'negative_prompt':'no subtitles'}
                    return {'status':'checked','tokens':600,'negative_tokens':1,'limit':512,'fits':False}
                return {'status':'checked','tokens':42,'negative_tokens':3,'limit':512,'fits':True}
            self.plugin.check_prompt_budget=probe
            record=await self.prepare()
        plan=record['plan']
        self.assertEqual(len(calls),2)
        self.assertNotEqual(calls[0][0],calls[1][0])
        self.assertEqual(plan['token_budget']['tokens'],42)
        self.assertTrue(plan['token_budget']['fits'])
        self.assertEqual(plan['prompt_repair']['status'],'real_model_rewrite')
        self.assertEqual(plan['spec']['seed'],42)
        self.assertIn('sword: false',plan['spec']['prompt'])
        self.assertEqual(sum(path=='/api/chat' for path,_ in state['calls']),2)
        self.assertEqual(sum(path=='/api/generate' for path,_ in state['calls']),2)
        self.assertEqual(self.executor.calls,[])


if __name__=='__main__': unittest.main()

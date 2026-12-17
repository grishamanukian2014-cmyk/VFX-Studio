"""Real CPU preparation integration, bounded plan validation and cancellation.

No LLM/video generator inference. Only the cancellation race substitutes a
clearly test-only blocking CPU function; it never fabricates an output asset.
"""
import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.assets import AssetStore
from core.edge_jobs import EdgeJobs
from core.edit_jobs import EditJobs
from core.edges import ProcessingCancelled
from core.media import VideoStreamWriter
from core.model_adapter import Frame
from orchestration import PlanValidationError
from orchestration.preparation import (PreparationFailed,preparation_catalog,run_preparations,validate_preparations)
from test_scene_geometry import fixture as scene_fixture,CAMERA

SOURCE,SHOT,HERO = ('a'*32,'b'*32,'c'*32)


class PreparationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.assets = AssetStore(self.folder)
        self.edges = EdgeJobs(self.folder,self.assets)
        self.edits = EditJobs(self.folder,self.assets,None)
        path = self.assets.folder/(SOURCE+'.mp4')
        import cv2
        import numpy as np
        with VideoStreamWriter(path,32,48,10) as writer:
            for index in range(10):
                image = np.zeros((48,32,3),dtype='uint8')
                cv2.rectangle(image,(2+index,5),(20,36),(255,255,255),2)
                writer.append(Frame(32,48,image.tobytes()))
        self.assets.add(self.assets.inspect(SOURCE,path,'actual-source.mp4','source'))
        self.document = {'entities':[], 'shots':[{'id':SHOT,'entity_ids':[],
            'inputs':{'source':SOURCE,'controls':{},'references':[]},'constraints':[]}]}

    async def asyncTearDown(self):
        await self.edges.close(); await self.edits.close()
        for attempt in range(20):
            try: self.temp.cleanup(); break
            except OSError as error:
                if getattr(error,'winerror',None)!=145 or attempt==19: raise
                await asyncio.sleep(.05)

    def step(self,tool='canny.video',**extra):
        return {'id':'prepared','tool':tool,'source':SOURCE,'settings':{},**extra}

    async def run_steps(self,steps,**extra):
        return await run_preparations(steps,document=self.document,shot_id=SHOT,assets=self.assets,
            edge_jobs=self.edges,edit_jobs=self.edits,contour_export=extra.get('contour_export'))

    async def test_actual_ffmpeg_then_canny_outputs_registered_video_and_keeps_canon(self):
        original = deepcopy(self.document)
        result = await self.run_steps([
            self.step('ffmpeg.edit',id='trimmed',settings={'start':.1,'end':.8}),
            self.step(id='contours',source='step:trimmed',settings={'low':50,'high':100})])
        self.assertEqual(self.document,original)
        self.assertEqual(result['dependency_ids'],[SOURCE])
        output = result['outputs']['contours']
        self.assertEqual(output['role'],'edges')
        self.assertEqual((output['width'],output['height'],output['frames'],output['fps']),(32,48,7,10))
        self.assertNotIn('path',output)
        self.assertEqual([value['status'] for value in result['trace']],['completed','completed'])
        self.assertEqual(result['trace'][1]['source_id'],result['outputs']['trimmed']['id'])
        self.assertEqual(self.assets.items[output['id']]['provenance']['method'],'opencv_canny')
        import cv2
        capture = cv2.VideoCapture(self.assets.items[output['id']]['path'])
        try:
            count = 0
            while True:
                ok,frame = capture.read()
                if not ok: break
                self.assertEqual(frame.shape,(48,32,3)); count += 1
            self.assertEqual(count,7)
        finally: capture.release()

    async def test_all_steps_validate_before_any_real_job_is_submitted(self):
        with self.assertRaises(PlanValidationError):
            await self.run_steps([self.step(),self.step(id='bad',tool='shell.exec')])
        self.assertEqual(self.edges.jobs,{})
        self.assertEqual(self.edits.jobs,{})
        self.assertEqual(set(self.assets.items),{SOURCE})

    async def test_sources_and_dependencies_cannot_escape_the_selected_shot(self):
        for source in ('C:/private.mp4','d'*32,'step:later','step:prepared'):
            with self.subTest(source=source),self.assertRaises(PlanValidationError):
                validate_preparations([self.step(source=source)],self.document,SHOT,self.assets)
        with self.assertRaises(PlanValidationError):
            validate_preparations([self.step(),self.step()],self.document,SHOT,self.assets)
        with self.assertRaises(PlanValidationError):
            validate_preparations([self.step(id=f'step{index}') for index in range(4)],self.document,SHOT,self.assets)

    async def test_strict_tool_parameters_reject_coercion_nonfinite_and_shell_fields(self):
        for settings in ({'low':True},{'blur':3.0},{'invert':'false'},{'fps':float('nan')},
                         {'command':'whoami'},{'low':200,'high':100}):
            with self.subTest(settings=settings),self.assertRaises(PlanValidationError):
                validate_preparations([self.step(settings=settings)],self.document,SHOT,self.assets)
        for settings in ({'volume':3},{'mute':True},{'rotation':45},{'crop_left':32},{'speed':0}):
            with self.subTest(settings=settings),self.assertRaises(PlanValidationError):
                validate_preparations([self.step('ffmpeg.edit',settings=settings)],self.document,SHOT,self.assets)

    async def test_ffmpeg_does_not_desynchronise_mask_or_entity_reference(self):
        shot = self.document['shots'][0]
        for name in ('mask','end_frame','references'):
            shot['inputs'][name] = ['f'*32] if name=='references' else 'f'*32
            with self.assertRaises(PlanValidationError):
                validate_preparations([self.step('ffmpeg.edit')],self.document,SHOT,self.assets)
            self.assertNotIn('ffmpeg.edit',{value['id'] for value in preparation_catalog(self.document,SHOT,self.assets)})
            shot['inputs'].pop(name)
        self.document['entities']=[{'id':HERO,'reference_ids':['f'*32]}]
        shot['entity_ids']=[HERO]
        with self.assertRaises(PlanValidationError):
            validate_preparations([self.step('ffmpeg.edit')],self.document,SHOT,self.assets)

    async def test_disabled_contours_are_neither_offered_nor_executed(self):
        for kind in ('edges','shape'):
            self.document['shots'][0]['constraints']=[{'kind':kind,'mode':'off'}]
            catalog = preparation_catalog(self.document,SHOT,self.assets)
            self.assertEqual([value['id'] for value in catalog],['ffmpeg.edit'])
            with self.assertRaises(PlanValidationError): await self.run_steps([self.step()])
        self.assertEqual(self.edges.jobs,{})

    async def test_actual_cpu_scene_contours_use_exact_camera_and_registered_edges(self):
        from scene_geometry import render_contours
        self.document['scene']=scene_fixture()
        shot = self.document['shots'][0]
        shot['camera_id'],shot['scene_frame']=CAMERA,1
        async def contour_export(scene,camera_id,frame,end_frame,contour_ids=None,line_width=1):
            ident=uuid.uuid4().hex; path=self.assets.folder/(ident+'.mp4')
            def render():
                import numpy as np
                with VideoStreamWriter(path,64,64,24) as writer:
                    for index in range(frame,end_frame+1):
                        image,_=render_contours(scene,camera_id,index,contour_ids=contour_ids,line_width=line_width)
                        rgb=np.frombuffer(image.pixels,dtype='uint8').repeat(3).tobytes()
                        writer.append(Frame(64,64,rgb))
                return self.assets.inspect(ident,path,'Actual CPU scene contours.mp4','edges')
            item=await asyncio.to_thread(render); self.assets.add(item)
            return {name:value for name,value in item.items() if name!='path'}
        result=await self.run_steps([{'id':'projected','tool':'scene.contours','settings':{'end_frame':2}}],
                                    contour_export=contour_export)
        output=result['outputs']['projected']
        self.assertEqual((output['role'],output['frames'],output['fps']),('edges',2,24))
        self.assertEqual(result['dependency_ids'],[])
        with self.assertRaises(PlanValidationError):
            validate_preparations([{'id':'projected','tool':'scene.contours','settings':{'frame':2}}],
                                  self.document,SHOT,self.assets)
        self.document['scene']['cameras'][0]['width']=2048
        with self.assertRaises(PlanValidationError):
            validate_preparations([{'id':'projected','tool':'scene.contours','settings':{}}],
                                  self.document,SHOT,self.assets)

    async def test_failure_does_not_invent_an_asset_or_mutate_world(self):
        original=deepcopy(self.document)
        Path(self.assets.items[SOURCE]['path']).unlink()
        with self.assertRaises(PreparationFailed) as failure: await self.run_steps([self.step()])
        self.assertEqual(failure.exception.trace[0]['status'],'failed')
        self.assertEqual(self.document,original)
        self.assertEqual(set(self.assets.items),{SOURCE})

    async def test_cancellation_waits_for_actual_cpu_task_cleanup(self):
        started,release=threading.Event(),threading.Event()
        def blocked_cpu(path,output,settings,stop,report):
            # Explicit test-only cancellation gate, no fabricated media.
            started.set()
            release.wait(5)
            if not stop.is_set(): raise AssertionError('Owned CPU job was not cancelled')
            raise ProcessingCancelled()
        with patch('core.edge_jobs.process_video',side_effect=blocked_cpu):
            task=asyncio.create_task(self.run_steps([self.step()]))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait,3))
                task.cancel(); await asyncio.sleep(.03)
                self.assertFalse(task.done(),'Caller released ownership before CPU cleanup')
                release.set()
                with self.assertRaises(asyncio.CancelledError): await task
            finally:
                release.set()
                if not task.done(): task.cancel(); await asyncio.gather(task,return_exceptions=True)
        self.assertEqual(list(self.edges.jobs.values())[0]['status'],'cancelled')
        self.assertEqual(set(self.assets.items),{SOURCE})


if __name__=='__main__': unittest.main()

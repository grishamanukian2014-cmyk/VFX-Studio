"""Director HTTP integration with real SQLite/media; no learned inference."""
import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from api import create_app
from core.configuration import EngineConfig, read_json
from core.registry import BackendRegistry
from fastapi.testclient import TestClient
from orchestration import PlannerUnavailable
from scene_geometry import render_contours
from test_director_service import author_document, HERO, SHOT, MetadataOnlyPlugin, NoInferenceExecutor
from test_scene_geometry import fixture as geometry_fixture, CAMERA

ROOT = Path(__file__).resolve().parents[1]


class DirectorApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.config = EngineConfig(self.folder,Path(sys.executable),'fixture',
            {'fixture':{'provider':'test-only','config':{}}},{})
        self.registry = BackendRegistry(); self.plugin = MetadataOnlyPlugin()
        self.registry.register('test-only',self.plugin)
        self.executor = NoInferenceExecutor()
        self.client = None
        self.open()

    def open(self):
        self.app = create_app(self.config,self.registry,ROOT,executor=self.executor)
        self.client = TestClient(self.app,base_url='http://127.0.0.1').__enter__()

    def close(self):
        if self.client is not None:
            client,self.client = self.client,None
            client.__exit__(None,None,None)

    def tearDown(self):
        self.close()
        for attempt in range(20):
            try: self.temp.cleanup(); break
            except OSError as exc:
                if getattr(exc,'winerror',None) != 145 or attempt == 19: raise
                time.sleep(.05)

    def create(self,document=None):
        response = self.client.post('/api/v1/projects',json={'document':document or author_document()})
        self.assertEqual(response.status_code,201,response.text)
        return response.json()

    def prepare(self,revision,**changes):
        request = {'revision_id':revision['id'],'shot_id':SHOT,'planner':'manual',
            'settings':{'width':32,'height':32,'frames':1,'fps':16,'steps':1,'guidance':1,
                        'seed':42,'match_source':False}}
        request.update(changes)
        return self.client.post(f"/api/v1/projects/{revision['project_id']}/plans",json=request)

    def test_script_revisions_conflict_and_restart_are_real_persistent_data(self):
        original = author_document(); first = self.create(original)
        project = first['project_id']
        self.assertEqual(first['document']['script'],original['script'])
        detail = self.client.get('/api/v1/projects/'+project)
        self.assertEqual(detail.status_code,200,detail.text)
        self.assertEqual(detail.json()['project']['head_revision'],first['id'])
        second_document = deepcopy(first['document']); second_document['title'] = 'Новая версия'
        second_document['script'] += 'Дополнение режиссёра'
        updated = self.client.post(f'/api/v1/projects/{project}/revisions',
            json={'parent_revision':first['id'],'document':second_document})
        self.assertEqual(updated.status_code,201,updated.text)
        second = updated.json()
        conflict = self.client.post(f'/api/v1/projects/{project}/revisions',
            json={'parent_revision':first['id'],'document':original})
        self.assertEqual(conflict.status_code,409,conflict.text)
        self.assertEqual(conflict.json()['current_revision'],second['id'])
        self.assertEqual(len(self.client.get(f'/api/v1/projects/{project}/revisions').json()),2)
        self.close(); self.open()
        self.assertEqual(self.client.get('/api/v1/projects').json()[0]['head_revision'],second['id'])
        self.assertEqual(self.client.get(f"/api/v1/projects/{project}/revisions/{first['id']}").json()['document']['script'],original['script'])
        self.assertEqual(self.client.get(f'/api/v1/projects/{project}').json()['revision']['document']['script'],second_document['script'])

    def test_plan_run_retains_exact_revision_and_world_lineage(self):
        revision = self.create()
        response = self.prepare(revision)
        self.assertEqual(response.status_code,201,response.text)
        record = response.json(); plan = record['plan']
        self.assertEqual(plan['planner'],'manual'); self.assertFalse(plan['ai'])
        self.assertIn('sword: false',plan['spec']['prompt'])
        self.assertEqual(plan['quality']['semantic'],'not_evaluated')
        self.assertEqual(self.executor.calls,[])
        project = revision['project_id']
        fetched = self.client.get(f"/api/v1/projects/{project}/plans/{record['id']}")
        self.assertEqual(fetched.json(),record)
        document = deepcopy(revision['document']); document['style'] = 'Новый свет'
        updated = self.client.post(f'/api/v1/projects/{project}/revisions',
            json={'parent_revision':revision['id'],'document':document})
        self.assertEqual(updated.status_code,201,updated.text)
        run = self.client.post(f"/api/v1/projects/{project}/plans/{record['id']}/run")
        self.assertEqual(run.status_code,202,run.text)
        value = run.json(); job = value['job']
        self.assertEqual(value['run']['revision_id'],revision['id'])
        self.assertEqual(job['provenance']['scene_revision'],revision['id'])
        self.assertEqual(job['provenance']['plan_id'],record['id'])
        request = read_json(self.folder/'jobs'/job['id']/'request.json')
        self.assertEqual(request['provenance'],job['provenance'])
        runs = self.client.get(f'/api/v1/projects/{project}/runs').json()
        self.assertEqual(runs[0]['job']['id'],job['id'])
        self.assertIn(runs[0]['job']['status'],('queued','running'))
        self.assertEqual(runs[0]['quality']['temporal'],'not_evaluated')

    def test_unavailable_ai_is_503_and_never_a_manual_plan(self):
        class UnavailableFixture:
            def build(self,*args,**kwargs): raise PlannerUnavailable('TEST Ollama unavailable')
        revision = self.create()
        with patch.object(self.app.state.director,'_ollama',return_value=UnavailableFixture()):
            response = self.prepare(revision,planner='ollama',model='test-only')
        self.assertEqual(response.status_code,503,response.text)
        self.assertEqual(response.json()['code'],'planner_unavailable')
        self.assertEqual(self.client.get(f"/api/v1/projects/{revision['project_id']}/plans").json(),[])
        self.assertEqual(self.executor.calls,[])

    def test_required_unsupported_and_manual_auto_selection_fail_before_jobs(self):
        document = author_document()
        document['shots'][0]['constraints'] = [{'kind':'shape','mode':'required','target_id':HERO}]
        revision = self.create(document)
        response = self.prepare(revision)
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(response.json()['code'],'unsupported_required_constraint')
        document = author_document(); document['shots'][0]['conditioning'] = 'auto'
        revision = self.create(document)
        response = self.prepare(revision)
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(response.json()['code'],'ai_selection_required')
        self.assertEqual(self.client.get('/api/v1/jobs').json(),[])
        self.assertEqual(self.executor.calls,[])

    def test_ai_resource_lease_blocks_both_generation_entry_points(self):
        revision = self.create()
        prepared = self.prepare(revision); self.assertEqual(prepared.status_code,201,prepared.text)
        async def occupy():
            self.app.state.director._ai_task = asyncio.create_task(asyncio.Event().wait())
        async def release():
            task = self.app.state.director._ai_task
            task.cancel(); await asyncio.gather(task,return_exceptions=True)
        self.client.portal.call(occupy)
        try:
            regular = self.client.post('/api/v1/jobs',json={'prompt':'TEST no generation','width':32,
                'height':32,'frames':1,'steps':1,'seed':42,'guidance':1,'match_source':False})
            self.assertEqual(regular.status_code,409,regular.text)
            directed = self.client.post(f"/api/v1/projects/{revision['project_id']}/plans/{prepared.json()['id']}/run")
            self.assertEqual(directed.status_code,409,directed.text)
            self.assertEqual(self.client.get('/api/v1/jobs').json(),[])
        finally: self.client.portal.call(release)

    def test_actual_contour_preview_and_export_are_managed_edges_not_ai(self):
        document = author_document(); document['scene'] = geometry_fixture()
        revision = self.create(document)
        base = f"/api/v1/projects/{revision['project_id']}/revisions/{revision['id']}/contours"
        preview = self.client.post(base+'/preview',json={'camera_id':CAMERA,'frame':1})
        self.assertEqual(preview.status_code,200,preview.text)
        self.assertEqual(preview.headers['content-type'],'image/png')
        self.assertEqual(preview.headers['cache-control'],'no-store')
        decoded = cv2.imdecode(np.frombuffer(preview.content,dtype='uint8'),cv2.IMREAD_COLOR)
        expected,metadata = render_contours(revision['document']['scene'],CAMERA,1)
        expected_rgb = np.frombuffer(expected.pixels,dtype='uint8').reshape(expected.height,expected.width)
        np.testing.assert_array_equal(decoded[:,:,0],expected_rgb)
        self.assertEqual(preview.headers['x-vfx-dependency-key'],metadata['dependency_key'])
        self.assertGreater(int(decoded.max()),0)
        exported = self.client.post(base+'/export',json={'camera_id':CAMERA,'frame':1,'end_frame':3})
        self.assertEqual(exported.status_code,201,exported.text)
        item = exported.json()
        self.assertEqual(item['role'],'edges')
        self.assertEqual(item['frames'],3); self.assertEqual(item['fps'],24)
        self.assertEqual(item['world_origin']['scene_revision'],revision['id'])
        self.assertNotIn('path',item)
        materials = self.client.get('/api/v1/director/materials').json()
        self.assertEqual([entry['id'] for entry in materials],[item['id']])
        self.assertNotIn('path',materials[0])
        source = self.app.state.assets.items[item['id']]['path']
        capture = cv2.VideoCapture(source)
        try:
            count = 0
            while True:
                ok,frame = capture.read()
                if not ok: break
                self.assertEqual(frame.shape,(64,64,3)); count += 1
            self.assertEqual(count,3)
        finally: capture.release()
        # Link the actual generated control asset into a new immutable author revision.
        document = deepcopy(revision['document'])
        document['shots'][0]['conditioning'] = 'edges'
        document['shots'][0]['inputs']['controls'] = {'edges':item['id']}
        changed = self.client.post(f"/api/v1/projects/{revision['project_id']}/revisions",
            json={'parent_revision':revision['id'],'document':document})
        self.assertEqual(changed.status_code,201,changed.text)
        plan = self.prepare(changed.json(),settings={'steps':1,'seed':42,'guidance':1})
        self.assertEqual(plan.status_code,201,plan.text)
        self.assertEqual(plan.json()['plan']['spec']['inputs']['controls'],{'edges':item['id']})
        self.assertEqual(plan.json()['plan']['spec']['frames'],3)
        self.assertEqual(self.executor.calls,[])

    def test_invalid_export_leaves_no_asset_or_job(self):
        document = author_document(); document['scene'] = geometry_fixture()
        revision = self.create(document)
        base = f"/api/v1/projects/{revision['project_id']}/revisions/{revision['id']}/contours"
        for request in ({'camera_id':CAMERA,'frame':1,'end_frame':90},
                        {'camera_id':CAMERA,'frame':1,'end_frame':4},
                        {'camera_id':CAMERA,'frame':1,'end_frame':1,'contour_ids':[]}):
            response = self.client.post(base+'/export',json=request)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.client.get('/api/v1/director/materials').json(),[])
        self.assertEqual(list(self.app.state.assets.folder.glob('*.mp4')),[])
        self.assertEqual(list(self.app.state.assets.folder.glob('*.partial.mp4')),[])
        self.assertEqual(self.client.get('/api/v1/jobs').json(),[])

    def test_cross_project_and_arbitrary_paths_do_not_resolve(self):
        first = self.create(); second = self.create()
        wrong = self.client.get(f"/api/v1/projects/{first['project_id']}/revisions/{second['id']}")
        self.assertEqual(wrong.status_code,404,wrong.text)
        response = self.client.post('/api/v1/projects',json={'document':{'title':'invalid',
            'shots':[{'brief':'scene','inputs':{'source':'C:/private.mp4'}}]}})
        self.assertEqual(response.status_code,400,response.text)


if __name__ == '__main__': unittest.main()

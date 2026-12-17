"""Desktop API contract over real FastAPI/domain; no model inference fixture."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from api import create_app
from core.configuration import EngineConfig
from core.registry import BackendRegistry
from test_cloud_api import MetadataOnlyPlugin
from test_parallel_api import BlockingNoInference


class DesktopContractTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.config=EngineConfig(self.folder,Path(sys.executable),'fixture',{'fixture':{'provider':'fixture','config':{}}},{})
        self.registry=BackendRegistry();self.registry.register('fixture',MetadataOnlyPlugin())
        self.app=create_app(self.config,self.registry,ROOT,executor=BlockingNoInference())
        self.client=TestClient(self.app,base_url='http://127.0.0.1').__enter__()

    def tearDown(self):self.client.__exit__(None,None,None);self.temp.cleanup()

    def test_offline_documentation_and_machine_readable_openapi(self):
        docs=self.client.get('/api-docs')
        self.assertEqual(docs.status_code,200)
        self.assertIn('VFXClient',docs.text)
        self.assertNotIn('cdn.',docs.text)
        schema=self.client.get('/openapi.json').json()
        operation=schema['paths']['/api/v1/jobs']['post']
        self.assertEqual(operation['summary'],'Create a video generation job')
        self.assertEqual(operation['tags'],['Generation'])
        self.assertEqual(self.client.get('/api/v1/info').json()['api_version'],1)
        self.assertEqual(self.client.get('/api/v1/queue').json()['max_workers'],1)

    def test_stable_validation_not_found_and_idempotency_errors(self):
        result=self.client.post('/api/v1/jobs',json={'steps':0})
        self.assertEqual(result.status_code,422)
        self.assertEqual(result.json()['error']['code'],'validation_error')
        result=self.client.get('/api/v1/jobs/'+'a'*32)
        self.assertEqual(result.status_code,404)
        self.assertEqual(result.json()['error']['code'],'not_found')
        result=self.client.post('/api/v1/jobs',headers={'Idempotency-Key':'bad'},json={'prompt':'x'})
        self.assertEqual(result.status_code,400)
        self.assertEqual(result.json()['error']['code'],'invalid_idempotency_key')

    def test_idempotency_survives_restart_and_rejects_different_body(self):
        body={'prompt':'No inference fixture','width':16,'height':16,'frames':1,'steps':1}
        headers={'Idempotency-Key':'custom-app-shot-001'}
        first=self.client.post('/api/v1/jobs',json=body,headers=headers)
        self.assertEqual(first.status_code,202,first.text)
        ident=first.json()['id']
        self.assertEqual(self.client.post('/api/v1/jobs',json=body,headers=headers).json()['id'],ident)
        different=self.client.post('/api/v1/jobs',json={**body,'prompt':'another shot'},headers=headers)
        self.assertEqual(different.status_code,409)
        self.assertEqual(different.json()['error']['code'],'idempotency_conflict')
        self.client.__exit__(None,None,None)
        self.app=create_app(self.config,self.registry,ROOT,executor=BlockingNoInference())
        self.client=TestClient(self.app,base_url='http://127.0.0.1').__enter__()
        repeated=self.client.post('/api/v1/jobs',json=body,headers=headers)
        self.assertEqual(repeated.status_code,202,repeated.text)
        self.assertEqual(repeated.json()['id'],ident)
        self.assertEqual(len(self.app.state.jobs.list()),1)


if __name__=='__main__':unittest.main()

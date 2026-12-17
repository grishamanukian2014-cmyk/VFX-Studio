"""Actual HTTP/SQLite queue integration; executor intentionally performs no AI."""
import asyncio
from pathlib import Path
import sys
import tempfile
import time
import unittest
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cloud_api import create_cloud_app, PREFIX
from cloud_settings import CloudSettings
from core.configuration import EngineConfig
from core.registry import BackendRegistry
from test_cloud_api import MetadataOnlyPlugin


class BlockingNoInference:
    def __init__(self):
        self.release=asyncio.Event();self.started=[];self.cancelled=[]
    async def run(self,payload,folder,on_event):
        self.started.append(folder.name)
        try:await self.release.wait()
        except asyncio.CancelledError:self.cancelled.append(folder.name);raise
        raise RuntimeError('Explicit HTTP lifecycle fixture; no inference performed')


class ParallelCloudTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.config=EngineConfig(self.folder,Path(sys.executable),'fixture',{'fixture':{'provider':'fixture','config':{}}},{})
        self.registry=BackendRegistry();self.registry.register('fixture',MetadataOnlyPlugin())
        self.settings=CloudSettings('http://127.0.0.1',allow_local_http=True,worker_processes=2,queue_capacity=1)
        self.executor=BlockingNoInference()
        self.app=create_cloud_app(self.config,self.registry,ROOT,self.settings,executor=self.executor)
        self.client=TestClient(self.app,base_url='http://127.0.0.1').__enter__()
        auth=self.client.post(PREFIX+'/auth/register',json={'email':'parallel@example.test','password':'parallel TEST password'}).json()
        self.headers={'X-CSRF-Token':auth['csrf_token']}
        self.user=auth['user']
        self.app.state.commerce.update_plan('free',{'generations_per_month':8,'max_pending':8})

    def tearDown(self):
        self.client.__exit__(None,None,None);self.temp.cleanup()

    def submit(self,index):
        return self.client.post(PREFIX+'/jobs',headers=self.headers,json={'prompt':'No inference test',
            'duration_seconds':1,'steps':1,'request_key':f'parallel-request-{index:04}'})

    def wait_running(self,count):
        for _ in range(100):
            status=self.client.get(PREFIX+'/queue').json()
            if status['running']==count:return status
            time.sleep(.01)
        self.fail('Queue did not reach expected running count')

    def test_two_slots_waiting_position_overflow_and_quota_rollback(self):
        jobs=[self.submit(i).json() for i in range(3)]
        status=self.wait_running(2)
        self.assertEqual(status['queued'],1)
        self.assertNotIn('workers',status) # Other users' job IDs remain private.
        waiting=self.client.get(PREFIX+'/jobs/'+jobs[2]['id']).json()
        self.assertEqual(waiting['status'],'queued');self.assertEqual(waiting['queue_position'],1)
        rejected=self.submit(3)
        self.assertEqual(rejected.status_code,429,rejected.text)
        self.assertEqual(rejected.json()['error']['code'],'queue_full')
        self.assertEqual(self.client.get(PREFIX+'/account').json()['usage']['used'],3)
        self.assertEqual(self.client.get(PREFIX+'/admin/queue').status_code,403)
        self.app.state.commerce.promote_user(self.user['email'])
        admin=self.client.get(PREFIX+'/admin/queue').json()
        self.assertEqual(len(admin['workers']),2)
        self.assertEqual({slot['job_id'] for slot in admin['workers']},{jobs[0]['id'],jobs[1]['id']})

    def test_cancel_one_frees_a_slot_for_waiting_job(self):
        jobs=[self.submit(i).json() for i in range(3)];self.wait_running(2)
        result=self.client.post(PREFIX+'/jobs/'+jobs[0]['id']+'/cancel',headers=self.headers)
        self.assertEqual(result.status_code,200)
        for _ in range(100):
            if jobs[2]['id'] in self.executor.started:break
            time.sleep(.01)
        self.assertIn(jobs[2]['id'],self.executor.started)
        self.assertEqual(self.client.get(PREFIX+'/jobs/'+jobs[1]['id']).json()['status'],'running')
        self.assertIn(jobs[0]['id'],self.executor.cancelled)

    def test_restart_preserves_waiting_reservation_and_requeues_snapshot(self):
        jobs=[self.submit(i).json() for i in range(3)];self.wait_running(2)
        self.client.__exit__(None,None,None)
        old_store=self.app.state.commerce
        self.assertEqual(old_store.get_owned_job(self.user['id'],jobs[2]['id'])['status'],'bound')
        executor=BlockingNoInference()
        self.app=create_cloud_app(self.config,self.registry,ROOT,self.settings,executor=executor)
        self.client=TestClient(self.app,base_url='http://127.0.0.1').__enter__()
        for _ in range(100):
            if executor.started:break
            time.sleep(.01)
        self.assertEqual(executor.started,[jobs[2]['id']])
        self.assertEqual(self.app.state.commerce.get_owned_job(self.user['id'],jobs[2]['id'])['status'],'bound')
        self.assertEqual(self.app.state.commerce.account(self.user['id'])['cloud']['remaining'],7)

    def test_invalid_worker_settings_fail_before_launch(self):
        for values in ({'worker_processes':0},{'worker_processes':True},{'queue_capacity':-1},
                {'worker_processes':2,'worker_devices':(0,)},{'worker_devices':(-1,)}):
            with self.assertRaises(ValueError):CloudSettings('https://example.test',**values)


if __name__=='__main__':unittest.main()

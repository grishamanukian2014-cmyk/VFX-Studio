"""Bounded scheduling and real child-process contracts; never AI inference.

The controllable executor deliberately fails. The OS-process fixture writes a
plain TEST marker, not a generated video; these tests certify scheduling only.
"""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core.configuration import EngineConfig, read_json, save_json
from core.execution import LocalProcessExecutor
from core.jobs import JobService, QueueFullError
from core.registry import BackendRegistry

SPEC = {'prompt':'Scheduler CPU fixture','width':16,'height':16,'frames':1,'fps':16,
        'steps':1,'guidance':1,'seed':42,'inputs':{}}


def process_exists(pid):
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            if ctypes.get_last_error()==87:return False
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return code.value==259
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True


class MetadataPlugin:
    def describe(self):return {'name':'Scheduling fixture metadata only'}
    def validate(self,spec,config):pass
    def status(self,config):return {'available':True,'fingerprint':'scheduling-fixture'}
    def create(self,*args):raise AssertionError('Do not load a model in scheduler tests')


class ControlledFailure:
    def __init__(self):
        self.started=asyncio.Queue();self.releases={};self.calls=[];self.active=0;self.peak=0;self.cancelled=[]
    async def run(self,payload,folder,on_event):
        ident=folder.name;self.calls.append((ident,deepcopy(payload)))
        release=self.releases[ident]=asyncio.Event()
        self.active+=1;self.peak=max(self.peak,self.active)
        self.started.put_nowait(ident)
        try:await release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(ident)
            await asyncio.sleep(.02) # A real executor must await child cleanup before its slot is reusable.
            raise
        finally:self.active-=1
        raise RuntimeError('Deliberate CPU scheduling fixture failure; no inference')
    async def next(self):return await asyncio.wait_for(self.started.get(),3)


class ParallelJobsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.config=EngineConfig(self.folder,Path(sys.executable),'fixture',
            {'fixture':{'provider':'fixture','config':{'device':'auto'}}},{})
        self.registry=BackendRegistry();self.registry.register('fixture',MetadataPlugin())
        self.executor=ControlledFailure();self.services=[]

    async def asyncTearDown(self):
        for service in self.services:await asyncio.wait_for(service.close(),5)
        self.temp.cleanup()

    async def service(self,**options):
        service=JobService(self.config,self.registry,self.executor,**options)
        self.services.append(service);await service.start();return service

    async def terminal(self,service,ident):
        async def poll():
            while service.get(ident)['status'] not in ('failed','completed','cancelled'):await asyncio.sleep(.005)
        await asyncio.wait_for(poll(),4)

    async def test_two_workers_bound_concurrency_and_keep_fifo_waiting_order(self):
        service=await self.service(max_workers=2,max_queue=3,worker_devices=[0,1])
        jobs=[service.submit(SPEC,{}) for _ in range(5)]
        self.assertEqual([await self.executor.next(),await self.executor.next()],[j['id'] for j in jobs[:2]])
        self.assertEqual(service.queue_status()['running'],2)
        self.assertEqual(service.queue_status()['queued'],3)
        self.assertEqual([service.get(j['id'])['queue_position'] for j in jobs],[0,0,1,2,3])
        self.assertEqual([service.get(j['id'])['worker_id'] for j in jobs[:2]],[1,2])
        self.executor.releases[jobs[1]['id']].set()
        self.assertEqual(await self.executor.next(),jobs[2]['id'])
        self.executor.releases[jobs[2]['id']].set()
        self.assertEqual(await self.executor.next(),jobs[3]['id'])
        self.assertEqual(self.executor.peak,2)
        self.assertEqual(self.executor.calls[0][1]['execution']['cuda_device'],0)
        self.assertEqual(self.executor.calls[1][1]['execution']['cuda_device'],1)
        self.assertEqual(self.executor.calls[2][1]['execution']['cuda_device'],1)
        for job in jobs:
            self.assertEqual(read_json(self.folder/'jobs'/job['id']/'request.json')['backend']['config']['device'],'auto')

    async def test_capacity_includes_workers_and_waiting_and_cancel_frees_queue(self):
        service=await self.service(max_workers=2,max_queue=1)
        jobs=[service.submit(SPEC,{}) for _ in range(3)]
        with self.assertRaises(QueueFullError):service.submit(SPEC,{})
        await self.executor.next();await self.executor.next()
        service.cancel(jobs[2]['id'])
        new=service.submit(SPEC,{})
        self.assertEqual(service.get(new['id'])['queue_position'],1)
        self.assertEqual(service.get(jobs[2]['id'])['queue_position'],None)
        self.executor.releases[jobs[0]['id']].set()
        self.assertEqual(await self.executor.next(),new['id'])

    async def test_cancelling_one_worker_never_interrupts_another(self):
        service=await self.service(max_workers=2,max_queue=1)
        jobs=[service.submit(SPEC,{}) for _ in range(3)]
        await self.executor.next();await self.executor.next()
        service.cancel(jobs[0]['id']);service.cancel(jobs[0]['id'])
        self.assertEqual(await self.executor.next(),jobs[2]['id'])
        self.assertEqual(self.executor.cancelled,[jobs[0]['id']])
        self.assertEqual(service.get(jobs[1]['id'])['status'],'running')
        self.assertEqual(self.executor.active,2)

    async def test_close_waits_for_all_cleanup_and_preserves_compatibility_fields(self):
        service=await self.service(max_workers=3,max_queue=1)
        jobs=[service.submit(SPEC,{}) for _ in range(4)]
        for _ in range(3):await self.executor.next()
        service.cancel(jobs[0]['id'])
        await asyncio.wait_for(service.close(),3)
        self.assertEqual(self.executor.active,0)
        self.assertEqual(set(self.executor.cancelled),{j['id'] for j in jobs[:3]})
        self.assertTrue(service._runner.done());self.assertIsNone(service._active)
        self.assertEqual(service.active_jobs,[])
        self.assertTrue(all(service.get(j['id'])['status']=='cancelled' for j in jobs))

    async def test_resume_obeys_capacity_and_runs_after_a_slot_frees(self):
        service=await self.service(max_workers=1,max_queue=0)
        first=service.submit(SPEC,{})
        await self.executor.next();self.executor.releases[first['id']].set();await self.terminal(service,first['id'])
        second=service.submit(SPEC,{})
        await self.executor.next()
        with self.assertRaises(QueueFullError):service.resume(first['id'])
        service.cancel(second['id']);await self.terminal(service,second['id'])
        resumed=service.resume(first['id']);self.assertEqual(resumed['attempts'],2)
        self.assertEqual(await self.executor.next(),first['id'])

    async def test_graceful_restart_preserves_waiting_jobs_but_not_active_work(self):
        service=await self.service(max_workers=1,max_queue=2,recover_queued=True)
        jobs=[service.submit(SPEC,{}) for _ in range(3)]
        await self.executor.next();await service.close()
        self.assertEqual(service.get(jobs[0]['id'])['status'],'cancelled')
        self.assertEqual([service.get(j['id'])['status'] for j in jobs[1:]],['queued','queued'])
        self.executor=ControlledFailure()
        restored=await self.service(max_workers=1,max_queue=2,recover_queued=True)
        self.assertEqual(await self.executor.next(),jobs[1]['id'])
        self.assertEqual(restored.get(jobs[2]['id'])['queue_position'],1)
        self.executor.releases[jobs[1]['id']].set()
        self.assertEqual(await self.executor.next(),jobs[2]['id'])

    async def test_bad_queued_snapshot_is_failed_without_running(self):
        service=await self.service(max_workers=1,max_queue=1,recover_queued=True)
        jobs=[service.submit(SPEC,{}) for _ in range(2)]
        await self.executor.next();await service.close()
        payload=read_json(self.folder/'jobs'/jobs[1]['id']/'request.json');payload['output']=str(self.folder/'foreign.mp4')
        save_json(self.folder/'jobs'/jobs[1]['id']/'request.json',payload)
        self.executor=ControlledFailure()
        restored=await self.service(recover_queued=True)
        self.assertEqual(restored.get(jobs[1]['id'])['status'],'failed')
        self.assertFalse(self.executor.calls)

    async def test_settings_validation_does_not_accept_bool_as_an_integer(self):
        for options in ({'max_workers':True},{'max_workers':0},{'max_workers':33},{'max_queue':-1},
            {'max_queue':True},{'worker_devices':[0,1]},{'worker_devices':[True]},
            {'worker_devices':[-1]},{'recover_queued':1}):
            with self.assertRaises(ValueError):JobService(self.config,self.registry,self.executor,**options)

    async def test_real_child_processes_are_distinct_bounded_and_cancelled_independently(self):
        script=self.folder/'TEST_process_worker.py'
        script.write_text('''import argparse,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--request');a=p.parse_args()
v=json.loads(Path(a.request).read_text());f=Path(v['output']).parent
(f/'TEST_started.json').write_text(json.dumps({'pid':os.getpid(),'execution':v.get('execution')}))
print(json.dumps({'type':'stage','stage':'TEST process waiting; no inference'}),flush=True)
while not (f/'TEST_release').exists():time.sleep(.02)
Path(v['output']).write_bytes(b'TEST scheduling artifact, not AI video')
''',encoding='utf-8')
        self.executor=LocalProcessExecutor(Path(sys.executable),script,{})
        service=await self.service(max_workers=2,max_queue=1)
        jobs=[service.submit(SPEC,{}) for _ in range(3)]
        async def started(ident):
            path=self.folder/'jobs'/ident/'TEST_started.json'
            async def wait():
                while not path.is_file():await asyncio.sleep(.01)
                return read_json(path)
            return await asyncio.wait_for(wait(),4)
        first,second=await asyncio.gather(started(jobs[0]['id']),started(jobs[1]['id']))
        self.assertNotEqual(first['pid'],second['pid'])
        # Windows venv python.exe may launch the actual interpreter as a child.
        # The executor reports its directly owned launcher PID; both identities are real.
        launch_pids={service.get(j['id'])['worker_pid'] for j in jobs[:2]}
        self.assertEqual(len(launch_pids),2)
        self.assertTrue(all(type(pid) is int and pid>0 for pid in launch_pids))
        self.assertEqual({worker['pid'] for worker in service.queue_status()['workers']},launch_pids)
        self.assertFalse((self.folder/'jobs'/jobs[2]['id']/'TEST_started.json').exists())
        service.cancel(jobs[0]['id']);await self.terminal(service,jobs[0]['id'])
        third=await started(jobs[2]['id'])
        self.assertNotIn(third['pid'],(first['pid'],second['pid']))
        self.assertEqual(service.get(jobs[1]['id'])['status'],'running')
        self.assertFalse(process_exists(first['pid']))
        for job in jobs[1:]:
            (self.folder/'jobs'/job['id']/'TEST_release').touch()
            await self.terminal(service,job['id'])
            self.assertEqual(service.get(job['id'])['status'],'completed')


if __name__=='__main__':unittest.main()

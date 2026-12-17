"""Real CPU subprocess lifecycle tests, never video model inference.

The protocol fixture writes explicitly TEST-only bytes rather than a video.
These checks certify reuse/isolation/cancellation, not generated media quality.
"""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_parallel_jobs import process_exists

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from core.persistent_execution import PersistentProcessExecutor


FIXTURE = '''import argparse,json,os,sys,time,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--serve',action='store_true');p.parse_args()
print('TEST-only process startup diagnostic',file=sys.stderr,flush=True)
for line in sys.stdin:
    envelope=json.loads(line);v=json.loads(Path(envelope['request']).read_text(encoding='utf-8'))
    ident=envelope['id'];folder=Path(v['output']).parent;mode=v.get('fixture_mode','success')
    def send(**items):
        print(json.dumps({'version':1,'id':ident,**items}),flush=True)
    send(event={'type':'stage','stage':'TEST-only process fixture','fixture_pid':os.getpid(),
                'cuda_mask':os.environ.get('CUDA_VISIBLE_DEVICES')})
    with (folder/'engine.log').open('a',encoding='utf-8') as log:
        log.write('TEST-only job diagnostic: '+folder.name+'\\n')
    if mode=='tree_wait':
        child_code='import os,time;from pathlib import Path;Path('+repr(str(folder/'actual-child.pid'))+').write_text(str(os.getpid()));time.sleep(3600)'
        grandchild=subprocess.Popen([sys.executable,'-c',child_code],
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        while not (folder/'actual-child.pid').exists():time.sleep(.01)
        send(event={'type':'stage','stage':'TEST-only child tree ready','fixture_child_pid':grandchild.pid,
                    'fixture_actual_child_pid':int((folder/'actual-child.pid').read_text())})
        while not (folder/'release').exists():time.sleep(.01)
        grandchild.terminate();grandchild.wait()
    if mode=='wait':
        while not (folder/'release').exists():time.sleep(.01)
    if mode=='crash':os._exit(17)
    if mode=='bad_id':
        ident='0'*32;send(done=True,ok=True);continue
    if mode=='failure':
        send(event={'type':'error','message':'TEST-only request failure'})
        send(done=True,ok=False);continue
    if mode!='missing_result':Path(v['output']).write_bytes(b'TEST-ONLY process fixture, not a generated video')
    send(done=True,ok=True)
'''


class PersistentExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.script = self.folder/'TEST_protocol_worker.py'
        self.script.write_text(FIXTURE, encoding='utf-8')
        self.executor = PersistentProcessExecutor(Path(sys.executable), self.script, {})
        self.tasks = []
        self.pids = set()
        self.serial = 0

    async def asyncTearDown(self):
        for task in self.tasks:
            if not task.done(): task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.executor.close()
        for pid in self.pids:
            self.assertFalse(process_exists(pid), f'Owned child {pid} was not cleaned up')
        self.temp.cleanup()

    def request(self, slot=1, mode='success', **extra):
        self.serial += 1
        folder = self.folder/f'job-{self.serial}'
        folder.mkdir()
        payload = {'version':1, 'output':str(folder/'result.mp4'),
                   'backend':{'provider':'fixture','config':{}}, 'resources':{},
                   'spec':{'prompt':'TEST-only metadata'},
                   'execution':{'worker_id':slot}, 'fixture_mode':mode, **extra}
        return payload, folder

    def events(self, destination, started=None):
        def event(item):
            destination.append(item)
            if item.get('type') == 'worker_process': self.pids.add(item['pid'])
            if item.get('fixture_pid'): self.pids.add(item['fixture_pid'])
            if item.get('fixture_child_pid'): self.pids.add(item['fixture_child_pid'])
            if item.get('fixture_actual_child_pid'): self.pids.add(item['fixture_actual_child_pid'])
            if started is not None and item.get('fixture_pid'): started.set()
        return event

    async def test_two_jobs_reuse_one_pid_and_separate_logs(self):
        first, folder1 = self.request()
        second, folder2 = self.request()
        before = deepcopy(first)
        events1, events2 = [], []
        await self.executor.run(first,folder1,self.events(events1))
        await self.executor.run(second,folder2,self.events(events2))
        self.assertEqual(first,before)
        self.assertEqual(events1[0]['pid'],events2[0]['pid'])
        self.assertFalse(events1[0]['reused'])
        self.assertTrue(events2[0]['reused'])
        self.assertEqual(self.executor.status()['live_workers'],1)
        self.assertFalse(self.executor.status()['workers'][0]['busy'])
        self.assertIn(folder1.name,(folder1/'engine.log').read_text())
        self.assertNotIn(folder2.name,(folder1/'engine.log').read_text())
        self.assertIn(folder2.name,(folder2/'engine.log').read_text())

    async def test_cancel_one_slot_preserves_another_and_restarts_cancelled_slot(self):
        payload1, folder1 = self.request(mode='wait')
        payload2, folder2 = self.request(slot=2)
        events1, events2, started = [], [], asyncio.Event()
        task = asyncio.create_task(self.executor.run(payload1,folder1,self.events(events1,started)))
        self.tasks.append(task)
        await asyncio.wait_for(started.wait(),3)
        await self.executor.run(payload2,folder2,self.events(events2))
        pid1, pid2 = events1[0]['pid'], events2[0]['pid']
        self.assertNotEqual(pid1,pid2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError): await task
        self.assertFalse(process_exists(pid1))
        self.assertTrue(process_exists(pid2))
        fresh, folder3 = self.request()
        events3 = []
        await self.executor.run(fresh,folder3,self.events(events3))
        self.assertNotEqual(events3[0]['pid'],pid1)
        self.assertFalse(events3[0]['reused'])
        follow, folder4 = self.request(slot=2)
        events4 = []
        await self.executor.run(follow,folder4,self.events(events4))
        self.assertEqual(events4[0]['pid'],pid2)
        self.assertTrue(events4[0]['reused'])

    async def test_crash_failed_request_bad_correlation_and_missing_result_evict(self):
        for mode, expected in [('crash','startup diagnostic'),('failure','request failure'),
                               ('bad_id','another request'),('missing_result','without a video')]:
            with self.subTest(mode=mode):
                payload, folder = self.request(mode=mode)
                events = []
                with self.assertRaisesRegex(RuntimeError, expected):
                    await asyncio.wait_for(self.executor.run(payload,folder,self.events(events)),4)
                self.assertFalse(process_exists(events[0]['pid']))
                self.assertEqual(self.executor.status()['live_workers'],0)
                if mode=='crash':
                    self.assertIn('startup diagnostic',(folder/'engine.log').read_text())
                fresh, new_folder = self.request()
                await self.executor.run(fresh,new_folder,self.events([]))
                # Make each following failing case start a genuinely warm child.

    async def test_resource_and_environment_changes_restart_process(self):
        first, folder1 = self.request()
        events1 = []
        await self.executor.run(first,folder1,self.events(events1))
        second, folder2 = self.request(resources={'cpu_threads':1})
        events2 = []
        await self.executor.run(second,folder2,self.events(events2))
        self.assertNotEqual(events1[0]['pid'],events2[0]['pid'])
        self.assertFalse(process_exists(events1[0]['pid']))
        self.executor.environment['TEST_ONLY_REVISION'] = '2'
        third, folder3 = self.request(resources={'cpu_threads':1})
        events3 = []
        await self.executor.run(third,folder3,self.events(events3))
        self.assertNotEqual(events2[0]['pid'],events3[0]['pid'])

    async def test_repeated_cancellation_cannot_abandon_child_cleanup(self):
        payload, folder = self.request(mode='wait')
        events, started = [], asyncio.Event()
        task = asyncio.create_task(self.executor.run(payload,folder,self.events(events,started)))
        self.tasks.append(task)
        await asyncio.wait_for(started.wait(),3)
        stop = self.executor._stop
        async def delayed_stop(worker, **options):
            await asyncio.sleep(.05)
            await stop(worker,**options)
        self.executor._stop = delayed_stop
        task.cancel()
        await asyncio.sleep(.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError): await task
        self.assertFalse(process_exists(events[0]['pid']))
        self.assertEqual(self.executor.status()['live_workers'],0)

    async def test_cancel_reaps_real_interpreter_and_its_child_then_restarts(self):
        payload,folder=self.request(mode='tree_wait')
        events,ready=[],asyncio.Event()
        record=self.events(events)
        def event(item):
            record(item)
            if item.get('fixture_child_pid'):ready.set()
        task=asyncio.create_task(self.executor.run(payload,folder,event))
        self.tasks.append(task)
        await asyncio.wait_for(ready.wait(),5)
        launcher=events[0]['pid']
        actual=next(item['fixture_pid'] for item in events if item.get('fixture_pid'))
        child=next(item['fixture_child_pid'] for item in events if item.get('fixture_child_pid'))
        actual_child=next(item['fixture_actual_child_pid'] for item in events if item.get('fixture_actual_child_pid'))
        # A Windows venv launcher is often distinct from os.getpid() in the
        # actual interpreter. Both, plus the interpreter's child, are owned.
        self.assertTrue(process_exists(actual))
        self.assertTrue(process_exists(child))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        for pid in (launcher,actual,child,actual_child):self.assertFalse(process_exists(pid),str(pid))
        fresh,new_folder=self.request();following=[]
        await self.executor.run(fresh,new_folder,self.events(following))
        self.assertFalse(following[0]['reused'])
        self.assertNotEqual(following[0]['pid'],launcher)

    async def test_post_spawn_request_write_failure_evicts_worker(self):
        payload,folder=self.request()
        with patch('core.persistent_execution.save_json',side_effect=OSError('TEST request disk failure')):
            with self.assertRaisesRegex(OSError,'TEST request disk failure'):
                await self.executor.run(payload,folder,self.events([]))
        self.assertEqual(self.executor.status()['live_workers'],0)
        fresh,new_folder=self.request()
        await self.executor.run(fresh,new_folder,self.events([]))

    async def test_post_spawn_log_failure_evicts_worker_and_preserves_original_error(self):
        payload,folder=self.request()
        # Opening a directory as the append log fails after the child exists.
        (folder/'engine.log').mkdir()
        with self.assertRaises(OSError):
            await self.executor.run(payload,folder,self.events([]))
        self.assertEqual(self.executor.status()['live_workers'],0)

    async def test_cancel_while_spawn_in_flight_collects_and_reaps_child(self):
        payload,folder=self.request()
        created=[];started=asyncio.Event()
        create=asyncio.create_subprocess_exec
        async def delayed_create(*args,**kwargs):
            child=await create(*args,**kwargs)
            created.append(child.pid)
            started.set()
            await asyncio.sleep(.05)
            return child
        with patch('core.persistent_execution.asyncio.create_subprocess_exec',side_effect=delayed_create):
            task=asyncio.create_task(self.executor.run(payload,folder,self.events([])))
            self.tasks.append(task)
            await asyncio.wait_for(started.wait(),3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
        self.pids.update(created)
        self.assertEqual(self.executor.status()['live_workers'],0)
        self.assertTrue(created)
        for pid in created:self.assertFalse(process_exists(pid))

    async def test_explicit_single_workers_may_share_one_gpu(self):
        first,folder1=self.request(mode='wait',execution={'worker_id':1,'cuda_device':0})
        second,folder2=self.request(slot=2,execution={'worker_id':2,'cuda_device':0})
        events,started=[],asyncio.Event()
        task=asyncio.create_task(self.executor.run(first,folder1,self.events(events,started)))
        self.tasks.append(task)
        await asyncio.wait_for(started.wait(),3)
        following=[]
        await self.executor.run(second,folder2,self.events(following))
        self.assertTrue(process_exists(events[0]['pid']))
        self.assertEqual(self.executor.status()['live_workers'],2)
        (folder1/'release').touch();await asyncio.wait_for(task,3)

    async def test_os_kill_or_wait_failure_never_strands_a_suspended_process(self):
        import psutil
        for wait_failure in (False,True):
            with self.subTest(wait_failure=wait_failure):
                owner=Mock();owner.pid=123456;owner.is_running.return_value=True
                owner.status.return_value=psutil.STATUS_STOPPED
                if not wait_failure:owner.kill.side_effect=psutil.AccessDenied(owner.pid)
                worker=SimpleNamespace(process=SimpleNamespace(pid=1))
                options={'side_effect':OSError('TEST wait failure')} if wait_failure else {'return_value':([],[owner])}
                with patch.object(PersistentProcessExecutor,'_capture_tree',return_value=([owner],[],[owner])), \
                        patch('psutil.wait_procs',**options):
                    with self.assertRaises((RuntimeError,OSError)):
                        await PersistentProcessExecutor._kill_tree(worker)
                owner.resume.assert_called_once()

    async def test_existing_or_wrong_output_never_accepted_as_success(self):
        first, folder = self.request()
        (folder/'result.mp4').write_bytes(b'TEST stale existing output')
        with self.assertRaisesRegex(ValueError,'existing'):
            await self.executor.run(first,folder,self.events([]))
        second, folder2 = self.request(output=str(self.folder/'foreign.mp4'))
        with self.assertRaisesRegex(ValueError,'job result'):
            await self.executor.run(second,folder2,self.events([]))
        self.assertEqual(self.executor.status()['live_workers'],0)

    async def test_idle_borrowed_slot_is_evicted_but_busy_slot_is_protected(self):
        idle, idle_folder = self.request(slot=2)
        idle_events = []
        await self.executor.run(idle,idle_folder,self.events(idle_events))
        group, group_folder = self.request(execution={'worker_id':1,'reserved_workers':[1,2]})
        await self.executor.run(group,group_folder,self.events([]))
        self.assertFalse(process_exists(idle_events[0]['pid']))
        busy, busy_folder = self.request(slot=2,mode='wait')
        busy_events, started = [], asyncio.Event()
        task = asyncio.create_task(self.executor.run(busy,busy_folder,self.events(busy_events,started)))
        self.tasks.append(task)
        await asyncio.wait_for(started.wait(),3)
        collision, collision_folder = self.request(execution={'worker_id':1,'reserved_workers':[1,2]})
        with self.assertRaisesRegex(RuntimeError,'active persistent'):
            await self.executor.run(collision,collision_folder,self.events([]))
        self.assertTrue(process_exists(busy_events[0]['pid']))
        (busy_folder/'release').touch()
        await asyncio.wait_for(task,3)

    async def test_close_reaps_active_and_idle_children_and_refuses_new_work(self):
        payload, folder = self.request(mode='wait')
        events, started = [], asyncio.Event()
        task = asyncio.create_task(self.executor.run(payload,folder,self.events(events,started)))
        self.tasks.append(task)
        await asyncio.wait_for(started.wait(),3)
        await asyncio.wait_for(self.executor.close(),5)
        with self.assertRaises(RuntimeError): await task
        self.assertFalse(process_exists(events[0]['pid']))
        fresh, new_folder = self.request()
        with self.assertRaisesRegex(RuntimeError,'closed'):
            await self.executor.run(fresh,new_folder,self.events([]))

    async def test_actual_worker_daemon_reports_error_and_job_traceback_without_model(self):
        await self.executor.close()
        self.executor = PersistentProcessExecutor(Path(sys.executable),ROOT/'src/worker.py',{})
        payload, folder = self.request(version=2)
        events = []
        with self.assertRaisesRegex(RuntimeError,'Unsupported worker protocol'):
            await asyncio.wait_for(self.executor.run(payload,folder,self.events(events)),5)
        self.assertIn('Unsupported worker protocol',(folder/'engine.log').read_text())
        self.assertFalse(process_exists(events[0]['pid']))


if __name__ == '__main__': unittest.main()

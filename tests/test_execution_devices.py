"""CPU-only child environment and restart-draining checks; no CUDA/model loads."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core.configuration import EngineConfig, read_json
from core.execution import LocalProcessExecutor, execution_environment
from core.jobs import JobService, QueueFullError
from core.registry import BackendRegistry
from test_parallel_jobs import ControlledFailure, MetadataPlugin, SPEC


class ExecutionDeviceTests(unittest.TestCase):
    def payload(self,device=None,backend_device='auto'):
        return {'execution':{'worker_id':1,'cuda_device':device},
            'backend':{'provider':'fixture','config':{'cuda_device':backend_device}},'spec':deepcopy(SPEC)}

    def test_unpinned_execution_preserves_environment_without_global_changes(self):
        environment={'CUDA_VISIBLE_DEVICES':'-1','OTHER':'keep'}
        payload=self.payload();before=deepcopy(payload)
        result=execution_environment(payload,environment)
        self.assertEqual(result,environment);self.assertIsNot(result,environment)
        self.assertEqual(payload,before)

    def test_pins_a_logical_index_inside_the_existing_visibility_mask(self):
        for mask,index,expected in (('7,3',1,'3'),('GPU-abc123,GPU-def456',0,'GPU-abc123'),
                ('MIG-abc123,MIG-def456',1,'MIG-def456')):
            environment={'CUDA_VISIBLE_DEVICES':mask,'OTHER':'keep'}
            payload=self.payload(index);before=deepcopy(payload)
            result=execution_environment(payload,environment)
            self.assertEqual(result,{'CUDA_VISIBLE_DEVICES':expected,'OTHER':'keep'})
            self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],mask)
            self.assertEqual(payload,before) # Includes exact backend/spec checkpoint identity.

    def test_no_parent_mask_uses_the_explicit_gpu_index(self):
        self.assertEqual(execution_environment(self.payload(3),{})['CUDA_VISIBLE_DEVICES'],'3')

    def test_invalid_assignments_and_incompatible_backend_are_rejected(self):
        for device in (-1,True,'0',1.5):
            with self.assertRaises(ValueError):execution_environment(self.payload(device),{})
        for backend in (1,-1,'0',True,False):
            with self.assertRaises(ValueError):execution_environment(self.payload(0,backend),{})
        for execution in ([],None,'0'):
            with self.assertRaises(ValueError):execution_environment({'execution':execution},{})
        with self.assertRaises(ValueError):execution_environment(self.payload(2),{'CUDA_VISIBLE_DEVICES':'3,7'})

    def test_ambiguous_or_disabled_parent_masks_are_rejected_when_pinning(self):
        for mask in ('','-1','0,,1',',0','0,','0,-1,1','0,0','foo','GPU-',42):
            with self.subTest(mask=mask):
                with self.assertRaises(ValueError):
                    execution_environment(self.payload(0),{'CUDA_VISIBLE_DEVICES':mask})


class ActualChildEnvironmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_child_is_pinned_without_mutating_parent_or_saved_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            script=folder/'TEST_env.py'
            script.write_text('''import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--request');a=p.parse_args()
v=json.loads(Path(a.request).read_text());f=Path(v['output']).parent
(f/'TEST_env.json').write_text(json.dumps({'mask':os.environ.get('CUDA_VISIBLE_DEVICES'),'scope':os.environ.get('VFX_TEST_SCOPE'),'backend':v['backend']}))
Path(v['output']).write_bytes(b'ENV TEST marker, not AI video')
''',encoding='utf-8')
            backend={'provider':'fixture','config':{'cuda_device':'auto'}}
            payload={'version':1,'output':str(folder/'result.mp4'),'spec':deepcopy(SPEC),
                'backend':backend,'execution':{'worker_id':2,'cuda_device':1}}
            before=deepcopy(payload)
            executor=LocalProcessExecutor(Path(sys.executable),script,{'CUDA_VISIBLE_DEVICES':'7,3','VFX_TEST_SCOPE':'only-child'})
            events=[]
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'9,8'}):
                await executor.run(payload,folder,events.append)
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'9,8')
            result=read_json(folder/'TEST_env.json')
            self.assertEqual(result['mask'],'3')
            self.assertEqual(result['scope'],'only-child')
            self.assertEqual(result['backend'],backend)
            self.assertEqual(payload,before)
            self.assertEqual(read_json(folder/'request.json')['backend'],backend)
            self.assertTrue(any(event.get('type')=='worker_process' and event.get('pid',0)>0 for event in events))

    async def test_smaller_restarted_pool_drains_all_previously_accepted_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            config=EngineConfig(folder,Path(sys.executable),'fixture',{'fixture':{'provider':'fixture','config':{}}},{})
            registry=BackendRegistry();registry.register('fixture',MetadataPlugin())
            first_executor=ControlledFailure()
            original=JobService(config,registry,first_executor,max_workers=2,max_queue=2,recover_queued=True)
            restored=None
            try:
                await original.start();jobs=[original.submit(SPEC,{}) for _ in range(4)]
                await first_executor.next();await first_executor.next();await original.close()
                second_executor=ControlledFailure()
                restored=JobService(config,registry,second_executor,max_workers=1,max_queue=0,recover_queued=True)
                await restored.start()
                self.assertEqual(await second_executor.next(),jobs[2]['id'])
                self.assertEqual(restored.get(jobs[3]['id'])['status'],'queued')
                with self.assertRaises(QueueFullError):restored.submit(SPEC,{})
                second_executor.releases[jobs[2]['id']].set()
                self.assertEqual(await second_executor.next(),jobs[3]['id'])
                with self.assertRaises(QueueFullError):restored.submit(SPEC,{})
                second_executor.releases[jobs[3]['id']].set()
                for _ in range(200):
                    if restored.get(jobs[3]['id'])['status']=='failed':break
                    await asyncio.sleep(.005)
                self.assertEqual(restored.get(jobs[3]['id'])['status'],'failed')
                new=restored.submit(SPEC,{})
                self.assertEqual(await second_executor.next(),new['id'])
            finally:
                await original.close()
                if restored:await restored.close()


if __name__=='__main__':unittest.main()

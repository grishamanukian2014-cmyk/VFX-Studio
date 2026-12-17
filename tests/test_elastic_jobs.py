"""Atomic GPU reservations with a blocking CPU fixture; no AI inference."""
import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from core.configuration import EngineConfig
from core.jobs import JobService, QueueFullError
from core.generation_checkpoint import GenerationCheckpoint
from core.registry import BackendRegistry
from core.execution import execution_environment
from test_parallel_jobs import ControlledFailure, MetadataPlugin, SPEC


class ParallelMetadata(MetadataPlugin):
    def describe(self): return {'parallel_attention_group_sizes':[1,2,4,8]}


class ElasticJobsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.folder=Path(self.temp.name)
        config=EngineConfig(self.folder,Path(sys.executable),'fixture',{'fixture':{'provider':'fixture','config':{}}},{})
        self.registry=BackendRegistry();self.registry.register('fixture',ParallelMetadata())
        self.executor=ControlledFailure()
        self.service=JobService(config,self.registry,self.executor,max_workers=4,max_queue=10,
            worker_devices=(0,1,2,3),elastic_max_devices=4,parallel_min_tokens=1,recover_queued=True)
        await self.service.start()

    async def asyncTearDown(self):
        await asyncio.wait_for(self.service.close(),5);self.temp.cleanup()

    async def wait_terminal(self,ident):
        async def poll():
            while self.service.get(ident)['status'] not in ('failed','completed','cancelled'):
                await asyncio.sleep(.005)
        await asyncio.wait_for(poll(),4)

    def submit(self):return self.service.submit(deepcopy(SPEC),{})

    async def test_single_job_reserves_all_free_devices_without_changing_model_identity(self):
        job=self.submit();self.assertEqual(await self.executor.next(),job['id'])
        payload=self.executor.calls[0][1]
        self.assertEqual(payload['execution']['cuda_devices'],[0,1,2,3])
        self.assertEqual(payload['backend'],{'provider':'fixture','config':{}})
        status=self.service.queue_status()
        self.assertEqual(status['running'],1);self.assertEqual(status['available_workers'],0)
        self.assertEqual({slot['job_id'] for slot in status['workers']},{job['id']})
        self.assertEqual(sum(slot['role']=='attention' for slot in status['workers']),3)

    async def test_waiting_jobs_are_fifo_and_reservations_release_on_cancel(self):
        first=self.submit();await self.executor.next()
        waiting=[self.submit() for _ in range(4)]
        await asyncio.sleep(.03)
        self.assertEqual(len(self.executor.calls),1)
        self.service.cancel(waiting[0]['id'])
        self.service.cancel(first['id'])
        self.assertEqual([await self.executor.next() for _ in range(3)],[j['id'] for j in waiting[1:]])
        occupied=[]
        for ident,payload in self.executor.calls[1:]:
            occupied.extend(payload['execution'].get('cuda_devices',[payload['execution']['cuda_device']]))
        self.assertEqual(len(occupied),len(set(occupied)))
        self.assertIn(first['id'],self.executor.cancelled)

    async def test_two_queued_jobs_share_pool_as_two_disjoint_pairs(self):
        jobs=[self.submit() for _ in range(2)]
        self.assertEqual([await self.executor.next(),await self.executor.next()],[j['id'] for j in jobs])
        groups=[call[1]['execution']['cuda_devices'] for call in self.executor.calls]
        self.assertEqual([len(group) for group in groups],[2,2])
        self.assertFalse(set(groups[0]) & set(groups[1]))

    async def test_unsupported_backend_uses_independent_single_gpu_jobs(self):
        self.registry._plugins['fixture']=MetadataPlugin()
        jobs=[self.submit() for _ in range(4)]
        for job in jobs:self.assertEqual(await self.executor.next(),job['id'])
        self.assertTrue(all('cuda_devices' not in call[1]['execution'] for call in self.executor.calls))

    async def test_pressure_does_not_resize_running_job_and_failure_releases_group(self):
        job=self.submit();await self.executor.next()
        later=self.submit();await asyncio.sleep(.02)
        self.assertEqual(self.service.get(later['id'])['queue_position'],1)
        self.executor.releases[job['id']].set()
        self.assertEqual(await self.executor.next(),later['id'])
        await self.wait_terminal(job['id'])
        self.assertEqual(len(self.executor.calls[1][1]['execution']['cuda_devices']),4)

    async def test_zero_waiting_capacity_counts_borrowed_gpu_slots(self):
        self.service.max_queue=0
        job=self.submit();await self.executor.next()
        self.assertEqual(self.service.queue_status()['available_workers'],0)
        with self.assertRaises(QueueFullError):
            self.submit()
        self.assertEqual(self.service.queue_status()['queued'],0)
        self.service.cancel(job['id'])
        await self.wait_terminal(job['id'])

    async def stopped_job_with_checkpoint(self):
        job=self.submit();await self.executor.next()
        self.service.cancel(job['id'])
        await self.wait_terminal(job['id'])
        async def released():
            while self.service._slot_jobs:
                await asyncio.sleep(.005)
        await asyncio.wait_for(released(),3)
        payload=self.service._read_payload(self.service._jobs[job['id']])
        GenerationCheckpoint(Path(payload['output']),payload['spec'],payload['backend'],
                             self.registry.get('fixture').describe())
        return job

    async def test_resume_rejects_removed_parallel_capability_before_enqueue(self):
        job=await self.stopped_job_with_checkpoint()
        self.registry._plugins['fixture']=MetadataPlugin()
        self.assertFalse(self.service.get(job['id'])['can_resume'])
        with self.assertRaisesRegex(ValueError,'прежнего числа GPU'):
            self.service.resume(job['id'])
        self.assertEqual(self.service.get(job['id'])['status'],'cancelled')
        self.assertEqual(self.service.queue_status()['queued'],0)
        self.assertTrue(all(not runner.done() for runner in self.service._runners))

    async def test_capability_change_after_resume_enqueue_fails_job_without_losing_worker(self):
        job=await self.stopped_job_with_checkpoint()
        self.service.resume(job['id'])
        # Simulate a backend capability update after accepted admission but
        # before the dispatcher reserves GPUs; no inference model is involved.
        self.registry._plugins['fixture']=MetadataPlugin()
        await self.wait_terminal(job['id'])
        result=self.service.get(job['id'])
        self.assertEqual(result['status'],'failed')
        self.assertIn('original GPU group',result['error'])
        self.assertEqual(self.service.queue_status()['available_workers'],4)
        self.assertTrue(all(not runner.done() for runner in self.service._runners))
        following=self.submit()
        self.assertEqual(await self.executor.next(),following['id'])
        self.assertNotIn('cuda_devices',self.executor.calls[-1][1]['execution'])


class GroupEnvironmentTests(unittest.TestCase):
    def test_group_remaps_visibility_and_does_not_mutate_request(self):
        payload={'execution':{'worker_id':1,'cuda_device':1,'cuda_devices':[1,0],'parallel_min_tokens':2048},
                 'backend':{'config':{}}}
        before=deepcopy(payload);environment={'CUDA_VISIBLE_DEVICES':'GPU-one,GPU-two'}
        result=execution_environment(payload,environment)
        self.assertEqual(result['CUDA_VISIBLE_DEVICES'],'GPU-two,GPU-one')
        self.assertEqual(result['VFX_ATTENTION_DEVICES'],'0,1')
        self.assertEqual(result['VFX_PARALLEL_MIN_TOKENS'],'2048')
        self.assertEqual(result['VFX_PARALLEL_ATTENTION'],'1')
        self.assertEqual(payload,before);self.assertEqual(environment,{'CUDA_VISIBLE_DEVICES':'GPU-one,GPU-two'})

    def test_malformed_or_outside_groups_are_rejected(self):
        for devices in ([],[0,0],[-1,0],[True,0],[1,0],[0,2]):
            with self.subTest(devices=devices),self.assertRaises(ValueError):
                execution_environment({'execution':{'cuda_device':0,'cuda_devices':devices},'backend':{'config':{}}},
                                      {'CUDA_VISIBLE_DEVICES':'5,6'})

    def test_single_slot_cannot_inherit_parallel_configuration(self):
        result=execution_environment({'execution':{'cuda_device':0},'backend':{'config':{}}},
            {'VFX_PARALLEL_ATTENTION':'1','VFX_ATTENTION_DEVICES':'0,1','VFX_PARALLEL_MIN_TOKENS':'10'})
        self.assertNotIn('VFX_PARALLEL_ATTENTION',result)


if __name__=='__main__':unittest.main()

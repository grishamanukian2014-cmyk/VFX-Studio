"""Lifecycle tests use deliberately failing executors, never an inference substitute."""
import asyncio
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from core.configuration import EngineConfig, save_json
from core.directory_lock import DirectoryLock
from core.execution import LocalProcessExecutor
from core.jobs import JobService
from core.registry import BackendRegistry


class TestPlugin:
    def describe(self): return {'name': 'Lifecycle test only'}
    def validate(self, spec, config): pass
    def status(self, config): return {'available': True, 'fingerprint': 'test-only'}


class BlockingFailure:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []
        self.cancelled = False

    async def run(self, payload, folder, on_event):
        self.on_event = on_event
        self.calls.append(deepcopy(payload))
        self.started.set()
        try: await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise RuntimeError('Deliberate test failure: no inference performed')


SPEC = {'prompt': 'test', 'width': 16, 'height': 16, 'frames': 1, 'fps': 16,
        'steps': 1, 'guidance': 1, 'seed': -1, 'inputs': {}}


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.config = EngineConfig(self.folder, Path(sys.executable), 'test',
            {'test': {'provider': 'test', 'config': {'snapshot': 'initial'}}}, {})
        self.registry = BackendRegistry()
        self.registry.register('test', TestPlugin())
        self.executor = BlockingFailure()
        self.service = JobService(self.config, self.registry, self.executor)
        await self.service.start()

    async def asyncTearDown(self):
        await asyncio.wait_for(self.service.close(), 3)
        self.tmp.cleanup()

    async def terminal(self, ident):
        async def poll():
            while self.service.get(ident)['status'] not in ('cancelled', 'failed', 'completed'):
                await asyncio.sleep(.01)
        await asyncio.wait_for(poll(), 3)

    async def test_queue_serializes_and_snapshots_config(self):
        first = self.service.submit(SPEC, {})
        second = self.service.submit(SPEC, {})
        self.config.backends['test']['config']['snapshot'] = 'changed'
        await asyncio.wait_for(self.executor.started.wait(), 3)
        self.assertEqual(len(self.executor.calls), 1)
        self.assertEqual(self.service.get(second['id'])['status'], 'queued')
        self.assertEqual(self.executor.calls[0]['backend']['config']['snapshot'], 'initial')
        self.executor.release.set()
        await self.terminal(first['id'])
        await self.terminal(second['id'])
        self.assertEqual(len(self.executor.calls), 2)
        self.assertEqual(self.executor.calls[1]['backend']['config']['snapshot'], 'initial')
        self.assertEqual(self.service.get(first['id'])['status'], 'failed')

    async def test_chunk_progress_survives_stage_events_and_never_goes_backwards(self):
        job = self.service.submit(SPEC,{})
        await asyncio.wait_for(self.executor.started.wait(),3)
        event = self.executor.on_event
        event({'type':'progress','step':1,'total':1,'chunk':1,'chunks':2,'overall':.49,'stage':'Part 1'})
        event({'type':'stage','stage':'Part 2: transformer.blocks.0'})
        current = self.service.get(job['id'])
        self.assertEqual(current['progress'],.49)
        self.assertEqual(current['stage'],'Part 2: transformer.blocks.0')
        event({'type':'progress','step':1,'total':1,'overall':.25})
        self.assertEqual(self.service.get(job['id'])['progress'],.49)
        event({'type':'progress','step':1,'total':1,'chunk':2,'chunks':2,'overall':.98})
        current = self.service.get(job['id'])
        self.assertEqual((current['progress'],current['chunk'],current['chunks']),(.98,2,2))

    async def test_queued_and_running_cancellation(self):
        first = self.service.submit(SPEC, {})
        second = self.service.submit(SPEC, {})
        await asyncio.wait_for(self.executor.started.wait(), 3)
        self.service.cancel(second['id'])
        self.service.cancel(first['id'])
        await self.terminal(first['id'])
        self.assertTrue(self.executor.cancelled)
        self.assertEqual(self.service.get(second['id'])['status'], 'cancelled')
        self.assertEqual(len(self.executor.calls), 1)

    async def test_shutdown_during_execution_does_not_hang(self):
        job = self.service.submit(SPEC, {})
        await asyncio.wait_for(self.executor.started.wait(), 3)
        await asyncio.wait_for(self.service.close(), 3)
        self.assertEqual(self.service.get(job['id'])['status'], 'cancelled')

    async def test_restart_marks_interrupted_job_and_preserves_history(self):
        await self.service.close()
        ident = 'a'*32
        save_json(self.folder/'jobs'/ident/'status.json', {'id': ident, 'status': 'running', 'created': 1})
        self.service = JobService(self.config, self.registry, self.executor)
        await self.service.start()
        self.assertEqual(self.service.get(ident)['status'], 'failed')
        self.assertIn('остановлен', self.service.get(ident)['error'])

    async def test_zero_exit_without_video_is_not_success(self):
        script = self.folder/'empty.py'
        script.write_text('pass')
        executor = LocalProcessExecutor(Path(sys.executable), script, {})
        with self.assertRaisesRegex(RuntimeError, 'without a video'):
            await executor.run({}, self.folder, lambda _: None)

    async def test_cancellation_terminates_actual_child(self):
        script = self.folder/'wait.py'
        script.write_text("import time, json\nprint(json.dumps({'type':'stage'}), flush=True)\ntime.sleep(30)\n")
        executor = LocalProcessExecutor(Path(sys.executable), script, {})
        started = asyncio.Event()
        task = asyncio.create_task(executor.run({}, self.folder, lambda _: started.set()))
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError): await asyncio.wait_for(task, 3)


class LockTests(unittest.TestCase):
    def test_second_service_cannot_use_same_data_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second = DirectoryLock(Path(temp)), DirectoryLock(Path(temp))
            first.acquire()
            try:
                with self.assertRaises(RuntimeError): second.acquire()
            finally: first.release()
            second.acquire()
            second.release()


if __name__ == '__main__': unittest.main()

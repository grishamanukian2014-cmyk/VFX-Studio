"""Persistence/transport contracts only. No inference adapter can be created."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.configuration import EngineConfig, read_json
from core.jobs import JobService
from core.registry import BackendRegistry


class MetadataPlugin:
    def describe(self): return {'dimension_multiple': 16, 'frame_multiple': 1, 'frame_offset': 1}
    def validate(self, spec, config): pass
    def status(self, config): return {'available': True, 'fingerprint': 'test-metadata-only'}
    def create(self, config, options): raise AssertionError('No inference in benchmark transport tests')


class MetadataExecutor:
    def __init__(self, events): self.events = events
    async def run(self, payload, folder, on_event):
        for event in self.events: on_event(deepcopy(event))
        raise RuntimeError('Deliberate metadata-only executor failure; no generation')


def report(seconds=1):
    return {'format': 'vfx-benchmark', 'version': 1, 'status': 'completed',
            'workload': {'test_scope': 'metadata transport', 'seed': 42},
            'wall_seconds': seconds, 'stages': {}, 'metadata': {'weight_cache': {'gpu_hits': 2}},
            'quality': None}


class JobBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = EngineConfig(self.root, Path(sys.executable), 'test',
                                   {'test': {'provider': 'test', 'config': {}}}, {})
        self.registry = BackendRegistry(); self.registry.register('test', MetadataPlugin())
        self.executor = MetadataExecutor([])
        self.jobs = JobService(self.config, self.registry, self.executor)

    async def asyncTearDown(self):
        await self.jobs.close()
        for attempt in range(20):
            try:
                self.temporary.cleanup()
                break
            except OSError as exc:
                if sys.platform != 'win32' or getattr(exc, 'winerror', None) != 145 or attempt == 19:
                    raise
                await asyncio.sleep(.05)

    def submit(self):
        spec = {'prompt': 'metadata test', 'width': 16, 'height': 16, 'frames': 1,
                'fps': 24, 'seed': 42, 'steps': 1, 'guidance': 1, 'options': {},
                'match_source': False, 'inputs': {}}
        public = self.jobs.submit(spec, {})
        return self.jobs._jobs[public['id']]

    async def test_plan_and_benchmark_saved_atomically_survive_service_restart(self):
        self.executor.events = [
            {'type': 'stage', 'stage': 'Memory admission', 'chunk': 1, 'chunks': 1,
             'memory_plan': {'mode': 'sequential', 'gpu_cache_bytes': 64}},
            {'type': 'benchmark', 'report': report()},
        ]
        job = self.submit()
        await self.jobs._execute(job, 1)
        public = self.jobs.get(job['id'])
        self.assertEqual(public['status'], 'failed')
        self.assertEqual(public['memory_plan']['gpu_cache_bytes'], 64)
        self.assertEqual(public['benchmark']['metadata']['weight_cache']['gpu_hits'], 2)
        self.assertEqual(public['benchmark_window'], 1)
        saved = read_json(self.jobs.benchmark_path(job['id'], 1))
        self.assertEqual(saved['engine_context'], {'job': job['id'], 'window': 1, 'attempt': 1})
        self.assertEqual(public['benchmark_url'], f"/api/v1/jobs/{job['id']}/benchmarks/1")
        await self.jobs.close()
        restored = JobService(self.config, self.registry, self.executor)
        await restored.start()
        try:
            self.assertEqual(restored.get(job['id'])['benchmark'], saved)
            self.assertEqual(read_json(restored.benchmark_path(job['id'], 1)), saved)
        finally: await restored.close()

    async def test_resume_replaces_same_window_summary_with_current_attempt(self):
        job = self.submit()
        self.executor.events = [{'type': 'benchmark', 'chunk': 1, 'report': report(2)}]
        await self.jobs._execute(job, 1)
        self.jobs.resume(job['id'])
        self.executor.events = [{'type': 'benchmark', 'chunk': 1, 'report': report(1)}]
        await self.jobs._execute(job, 2)
        public = self.jobs.get(job['id'])
        self.assertEqual(len(public['benchmarks']), 1)
        self.assertEqual(public['benchmarks'][0]['attempt'], 2)
        self.assertEqual(public['benchmark']['wall_seconds'], 1)
        self.assertEqual(read_json(self.jobs.benchmark_path(job['id'], 1))['engine_context']['attempt'], 2)

    async def test_invalid_native_reports_do_not_publish_saved_report(self):
        for invalid in ({'chunk': True}, {'chunk': '../secret'},
                        {'report': {'format': 'made-up', 'status': 'completed'}},
                        {'report': dict(report(), wall_seconds=float('nan'))}):
            job = self.submit()
            self.executor.events = [{'type': 'benchmark', 'chunk': 1, 'report': report(), **invalid}]
            await self.jobs._execute(job, 1)
            self.assertEqual(job['status'], 'failed')
            self.assertNotIn('benchmark_url', job)
            with self.assertRaises(FileNotFoundError): self.jobs.benchmark_path(job['id'], 1)

    async def test_report_path_accepts_only_known_job_and_integer_window(self):
        job = self.submit()
        with self.assertRaises(KeyError): self.jobs.benchmark_path('../unrelated', 1)
        for invalid in (0, -1, True, '1', '../other'):
            with self.assertRaises(ValueError): self.jobs.benchmark_path(job['id'], invalid)

    async def test_total_report_preserves_attempts_and_labels_worker_scope(self):
        job = self.submit()
        self.executor.events = [{'type': 'benchmark_summary', 'report': report(3)}]
        await self.jobs._execute(job, 1)
        first = read_json(self.jobs.benchmark_total_path(job['id'], 1))
        self.assertEqual(first['engine_context'], {'job': job['id'], 'attempt': 1, 'scope': 'worker'})
        self.jobs.resume(job['id'])
        self.executor.events = [{'type': 'benchmark_summary', 'report': report(2)}]
        await self.jobs._execute(job, 2)
        self.assertEqual(read_json(self.jobs.benchmark_total_path(job['id'], 1)), first)
        self.assertEqual(read_json(self.jobs.benchmark_total_path(job['id'], 2))['wall_seconds'], 2)
        public = self.jobs.get(job['id'])
        self.assertEqual(public['benchmark_summary']['engine_context']['attempt'], 2)
        self.assertEqual(public['benchmark_summary_url'], f"/api/v1/jobs/{job['id']}/benchmarks/total/2")
        for invalid in (True, 0, '../outside'):
            with self.assertRaises(ValueError): self.jobs.benchmark_total_path(job['id'], invalid)
        with self.assertRaises(KeyError): self.jobs.benchmark_total_path('../outside', 1)


if __name__ == '__main__': unittest.main()

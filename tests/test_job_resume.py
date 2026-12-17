"""Durable resume contracts, using failing executors and small RGB fixtures only."""
import asyncio
import builtins
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fastapi.testclient import TestClient
from api import create_app
from core.configuration import EngineConfig, read_json, save_json
from core.generation_checkpoint import GenerationCheckpoint, checkpoint_directory
from core.jobs import JobService
from core.model_adapter import Frame
from core.registry import BackendRegistry


class ResumeTestPlugin:
    """Validation metadata only; this plugin cannot construct an inference adapter."""
    def __init__(self):
        self.validated = []

    def describe(self):
        return {'name': 'Resume lifecycle test only', 'dimension_multiple': 16,
                'frame_multiple': 1, 'frame_offset': 1, 'default_chunk_frames': 3}

    def validate(self, spec, config):
        self.validated.append((deepcopy(spec), deepcopy(config)))

    def status(self, config):
        return {'available': True, 'fingerprint': config.get('snapshot', 'fixture')}

    def create(self, *args):
        raise AssertionError('Job resume metadata must not construct a model adapter')


class RecordingFailure:
    """Record submitted snapshots, block on demand, and deliberately fail every run."""
    def __init__(self):
        self.started = asyncio.Queue()
        self.release = asyncio.Event()
        self.calls = []
        self.cancelled = []

    async def run(self, payload, folder, on_event):
        captured = deepcopy(payload)
        self.calls.append(captured)
        self.started.put_nowait(captured)
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(folder.name)
            raise
        raise RuntimeError('Deliberate resume test failure; no inference performed')

    async def next_call(self):
        return await asyncio.wait_for(self.started.get(), 3)


SPEC = {'prompt': 'Saved original scene', 'negative_prompt': 'Saved exclusions',
        'width': 16, 'height': 16, 'frames': 6, 'fps': 24, 'steps': 5,
        'guidance': 3, 'seed': -1, 'black_generates': False, 'match_source': False,
        'inputs': {'references': ['saved-reference-asset']}, 'options': {'dtype': 'fp16'}}


def registry():
    result = BackendRegistry()
    plugin = ResumeTestPlugin()
    result.register('resume-test-only', plugin)
    return result, plugin


def config(folder):
    return EngineConfig(folder, Path(sys.executable), 'saved-backend',
        {'saved-backend': {'provider': 'resume-test-only', 'config': {'snapshot': 'original'}}}, {})


def committed_checkpoint(output, payload, capabilities, count=1):
    checkpoint = GenerationCheckpoint(output, payload['spec'], payload['backend'], capabilities)
    for ordinal in range(1, count + 1):
        window = checkpoint.manifest['timeline']['windows'][ordinal - 1]
        spec = payload['spec']
        frames = [Frame(spec['width'], spec['height'], bytes([ordinal]) * spec['width'] * spec['height'] * 3)
                  for _ in range(window['count'])]
        checkpoint.commit(ordinal, frames, 'rgb-fixture-only')
    return checkpoint


class JobResumeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.input = self.folder / 'reference.fixture'
        self.input.write_bytes(b'Test-only saved input identity')
        self.config = config(self.folder)
        self.registry, self.plugin = registry()
        self.executor = RecordingFailure()
        self.service = JobService(self.config, self.registry, self.executor)
        await self.service.start()

    async def asyncTearDown(self):
        await asyncio.wait_for(self.service.close(), 3)
        self.temp.cleanup()

    def submit(self, **changes):
        return self.service.submit(dict(deepcopy(SPEC), **changes), {'references': [str(self.input)]})

    def request_path(self, job):
        return self.folder / 'jobs' / job['id'] / 'request.json'

    def output(self, job):
        return self.folder / 'jobs' / job['id'] / 'result.mp4'

    async def terminal(self, ident):
        async def wait():
            while self.service.get(ident)['status'] not in ('failed', 'cancelled', 'completed'):
                await asyncio.sleep(.01)
            return self.service.get(ident)
        return await asyncio.wait_for(wait(), 3)

    async def failed(self, **changes):
        job = self.submit(**changes)
        await self.executor.next_call()
        self.executor.release.set()
        await self.terminal(job['id'])
        self.executor.release.clear()
        return self.service.get(job['id'])

    async def test_restart_resume_retains_id_seed_settings_and_original_backend_snapshot(self):
        with patch('core.jobs.secrets.randbelow', return_value=741):
            job = self.submit()
        payload = await self.executor.next_call()
        checkpoint = committed_checkpoint(self.output(job), payload, self.plugin.describe())
        rgb_path = checkpoint.directory / 'chunk-000001.rgb'
        original_rgb = rgb_path.read_bytes()
        original_settings = deepcopy(job['settings'])
        await self.service.close()
        status_path = self.output(job).parent / 'status.json'
        status = read_json(status_path)
        status.update(status='running', stage='Persisted interrupted process')
        save_json(status_path, status)
        # Current selection and backend configuration change while the app is closed.
        changed = EngineConfig(self.folder, Path(sys.executable), 'new-default',
            {'new-default': {'provider': 'resume-test-only', 'config': {'snapshot': 'new'}}}, {})
        self.executor = RecordingFailure()
        self.service = JobService(changed, self.registry, self.executor)
        await self.service.start()
        restored = self.service.get(job['id'])
        self.assertEqual(restored['status'], 'failed')
        self.assertTrue(restored['can_resume'])
        self.assertEqual((restored['saved_frames'], restored['saved_chunks'], restored['total_chunks']), (3, 1, 3))
        self.output(job).write_bytes(b'Unfinished output fixture')
        partial = self.output(job).with_name('result.partial.mp4')
        partial.write_bytes(b'Unfinished encoder fixture')
        resumed = self.service.resume(job['id'])
        self.assertEqual((resumed['id'], resumed['seed'], resumed['backend']), (job['id'], 741, 'saved-backend'))
        self.assertEqual(resumed['status'], 'queued')
        self.assertEqual(resumed['attempts'], 2)
        self.assertEqual(resumed['settings'], original_settings)
        self.assertEqual(resumed['resume_kind'], 'chunks')
        self.assertAlmostEqual(resumed['progress'], .98 / 3)
        self.assertFalse(self.output(job).exists())
        self.assertFalse(partial.exists())
        self.assertEqual(rgb_path.read_bytes(), original_rgb)
        executed = await self.executor.next_call()
        self.assertEqual(executed['spec'], payload['spec'])
        self.assertEqual(executed['backend'], payload['backend'])
        self.assertTrue(executed['resume'])
        self.assertEqual(executed['output'], payload['output'])
        self.assertEqual(read_json(self.request_path(job)), executed)
        self.assertEqual(executed['spec']['inputs']['references'], [str(self.input)])

    async def test_cancelled_queued_job_resumes_once_despite_multiple_stale_queue_entries(self):
        job = self.submit(seed=91)
        self.service.cancel(job['id'])
        first_resume = self.service.resume(job['id'])
        self.service.cancel(job['id'])
        second_resume = self.service.resume(job['id'])
        self.assertEqual((first_resume['attempts'], second_resume['attempts']), (2, 3))
        self.assertEqual(second_resume['resume_kind'], 'restart')
        captured = await self.executor.next_call()
        self.assertEqual(captured['spec']['seed'], 91)
        self.assertFalse(captured['resume'])
        self.assertEqual(len(self.executor.calls), 1)
        with self.assertRaisesRegex(ValueError, 'остановленную'):
            self.service.resume(job['id'])
        self.executor.release.set()
        await self.terminal(job['id'])
        await asyncio.wait_for(self.service._queue.join(), 3)
        self.assertEqual(len(self.executor.calls), 1)
        self.assertEqual(self.service.get(job['id'])['attempts'], 3)

    async def test_cancel_resume_between_dequeue_and_task_start_keeps_second_then_first_order(self):
        first = self.submit(prompt='First', seed=81)
        second = self.submit(prompt='Second', seed=82)
        # The consumer dequeues first and schedules its task before that task runs.
        await asyncio.sleep(0)
        self.assertEqual(self.service.get(first['id'])['status'], 'queued')
        self.service.cancel(first['id'])
        self.service.resume(first['id'])
        captured = await self.executor.next_call()
        self.assertEqual(captured['spec']['prompt'], 'Second')
        self.service.cancel(second['id'])
        captured = await self.executor.next_call()
        self.assertEqual(captured['spec']['prompt'], 'First')
        self.assertEqual(captured['spec']['seed'], 81)
        self.assertEqual([call['spec']['prompt'] for call in self.executor.calls], ['Second', 'First'])
        self.executor.release.set()
        await self.terminal(first['id'])
        await asyncio.wait_for(self.service._queue.join(), 3)
        self.assertEqual(len(self.executor.calls), 2)

    async def test_active_unknown_and_completed_jobs_cannot_resume(self):
        job = self.submit()
        with self.assertRaises(ValueError):
            self.service.resume(job['id'])
        await self.executor.next_call()
        with self.assertRaises(ValueError):
            self.service.resume(job['id'])
        with self.assertRaises(KeyError):
            self.service.resume('missing-job')
        self.assertEqual(len(self.executor.calls), 1)
        self.service.cancel(job['id'])
        await self.terminal(job['id'])
        # A persisted completed status is a history fixture, not an executor success.
        self.service._update(self.service._jobs[job['id']], status='completed')
        self.assertFalse(self.service.get(job['id'])['can_resume'])
        with self.assertRaises(ValueError):
            self.service.resume(job['id'])

    async def test_missing_or_corrupt_saved_request_is_rejected_without_job_mutation(self):
        job = await self.failed()
        path = self.request_path(job)
        original = path.read_bytes()
        for damaged in (None, b'{invalid JSON', b'[]', b'{"version": 99}'):
            with self.subTest(request=damaged):
                if damaged is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(damaged)
                public = self.service.get(job['id'])
                self.assertFalse(public['can_resume'])
                self.assertTrue(public['resume_error'])
                with self.assertRaises(ValueError):
                    self.service.resume(job['id'])
                self.assertEqual(self.service.get(job['id'])['status'], 'failed')
                self.assertEqual(self.service.get(job['id'])['attempts'], 1)
                self.assertEqual(len(self.executor.calls), 1)
                path.write_bytes(original)

    async def test_missing_input_and_invalid_resolved_input_shape_are_rejected(self):
        job = await self.failed()
        self.input.unlink()
        self.assertFalse(self.service.get(job['id'])['can_resume'])
        with self.assertRaisesRegex(ValueError, 'файл удалён'):
            self.service.resume(job['id'])
        self.input.write_bytes(b'Restored test fixture')
        path = self.request_path(job)
        payload = read_json(path)
        for inputs in ([], {'references': 'not-a-list'}, {'controls': []}, {'references': [1]}):
            with self.subTest(inputs=inputs):
                corrupted = deepcopy(payload)
                corrupted['spec']['inputs'] = inputs
                save_json(path, corrupted)
                self.assertFalse(self.service.get(job['id'])['can_resume'])
                with self.assertRaises(ValueError):
                    self.service.resume(job['id'])
        self.assertEqual(len(self.executor.calls), 1)

    async def test_corrupt_manifest_and_truncated_committed_chunk_cannot_resume(self):
        job = await self.failed(seed=21)
        checkpoint = committed_checkpoint(self.output(job), read_json(self.request_path(job)), self.plugin.describe())
        manifest = checkpoint.directory / 'manifest.json'
        original = manifest.read_bytes()
        damaged_identity = json.loads(original)
        damaged_identity['request_identity'] = '0' * 64
        for damaged in (b'{corrupt manifest', json.dumps(damaged_identity).encode()):
            with self.subTest(manifest=damaged):
                manifest.write_bytes(damaged)
                public = self.service.get(job['id'])
                self.assertFalse(public['can_resume'])
                self.assertIn('manifest', public['resume_error'])
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    self.service.resume(job['id'])
                self.assertEqual(manifest.read_bytes(), damaged)
        manifest.write_bytes(original)
        rgb = checkpoint.directory / 'chunk-000001.rgb'
        rgb.write_bytes(rgb.read_bytes()[:-1])
        self.assertFalse(self.service.get(job['id'])['can_resume'])
        with self.assertRaisesRegex(ValueError, 'chunk 1 is corrupt'):
            self.service.resume(job['id'])
        self.assertEqual(len(self.executor.calls), 1)

    async def test_changed_saved_request_backend_input_and_model_identity_are_rejected(self):
        model = self.folder / 'model.safetensors'
        model.write_bytes(b'Identity fixture only; no model tensors')
        self.config.backends['saved-backend']['config']['checkpoint'] = str(model)
        job = await self.failed(seed=17)
        path = self.request_path(job)
        payload = read_json(path)
        committed_checkpoint(self.output(job), payload, self.plugin.describe())
        for field in ('prompt', 'backend'):
            with self.subTest(identity=field):
                changed = deepcopy(payload)
                if field == 'prompt':
                    changed['spec']['prompt'] = 'Changed request'
                else:
                    changed['backend']['config']['snapshot'] = 'Changed backend'
                save_json(path, changed)
                self.assertFalse(self.service.get(job['id'])['can_resume'])
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    self.service.resume(job['id'])
                save_json(path, payload)
        for resource in (self.input, model):
            with self.subTest(identity=resource.name):
                original, stat = resource.read_bytes(), resource.stat()
                resource.write_bytes(original + b' changed')
                self.assertFalse(self.service.get(job['id'])['can_resume'])
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    self.service.resume(job['id'])
                resource.write_bytes(original)
                os.utime(resource, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertTrue(self.service.get(job['id'])['can_resume'])
        self.assertEqual(len(self.executor.calls), 1)

    async def test_step_summary_and_resume_use_bounded_metadata_without_loading_models(self):
        job = await self.failed(seed=42)
        payload = read_json(self.request_path(job))
        checkpoint = committed_checkpoint(self.output(job), payload, self.plugin.describe())
        steps = checkpoint.directory / 'steps'
        steps.mkdir()
        # Tensor content is deliberately opaque: only the adapter may inspect it.
        (steps / 'state.safetensors').write_bytes(b'Unloaded adapter-state fixture')
        state = {'format': 'vfx-adapter-step-checkpoint', 'version': 1,
                 'request_identity': checkpoint.manifest['request_identity'], 'chunk': 2,
                 'completed_steps': 2, 'total_steps': 5, 'seed': 43, 'state_file': 'state.safetensors'}
        save_json(steps / 'latest.json', state)
        original_import, original_open = builtins.__import__, Path.open
        def guarded_import(name, *args, **kwargs):
            if name.split('.')[0].lower() in {'torch', 'safetensors', 'diffusers', 'transformers', 'wan', 'wan2gp'}:
                raise AssertionError('Service metadata must not import inference libraries: ' + name)
            return original_import(name, *args, **kwargs)
        def guarded_open(path, *args, **kwargs):
            if path.suffix in ('.rgb', '.safetensors'):
                raise AssertionError('Service metadata must not read RGB/tensor bytes')
            return original_open(path, *args, **kwargs)
        with patch('builtins.__import__', guarded_import), patch.object(Path, 'open', guarded_open):
            public = self.service.get(job['id'])
            listed = self.service.list()[0]
            self.assertEqual(public['resume_kind'], 'steps')
            self.assertTrue(public['can_resume'])
            self.assertEqual((public['saved_frames'], public['saved_chunks'], public['saved_steps'], public['total_chunks']), (3, 1, 2, 3))
            self.assertEqual(listed['saved_steps'], 2)
            resumed = self.service.resume(job['id'])
            self.assertAlmostEqual(resumed['progress'], (1 + 2 / 5) / 3 * .98)
        captured = await self.executor.next_call()
        self.assertTrue(captured['resume'])
        self.assertEqual(captured['spec'], payload['spec'])
        self.assertEqual(read_json(steps / 'latest.json'), state)

    async def test_invalid_step_metadata_is_rejected_before_executor_start(self):
        job = await self.failed(seed=42)
        payload = read_json(self.request_path(job))
        checkpoint = committed_checkpoint(self.output(job), payload, self.plugin.describe())
        steps = checkpoint.directory / 'steps'
        steps.mkdir()
        (steps / 'state.safetensors').write_bytes(b'Adapter-state fixture only')
        state = {'format': 'vfx-adapter-step-checkpoint', 'version': 1,
                 'request_identity': checkpoint.manifest['request_identity'], 'chunk': 2,
                 'completed_steps': 2, 'total_steps': 5, 'seed': 43, 'state_file': 'state.safetensors'}
        for changed in ({'seed': 42}, {'total_steps': 6}, {'request_identity': 'wrong'},
                        {'completed_steps': 0}, {'state_file': '../state.safetensors'}, {'state_file': 'missing.safetensors'}):
            with self.subTest(state=changed):
                save_json(steps / 'latest.json', dict(state, **changed))
                self.assertFalse(self.service.get(job['id'])['can_resume'])
                with self.assertRaises(ValueError):
                    self.service.resume(job['id'])
        self.assertEqual(len(self.executor.calls), 1)


class ResumeApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.config = config(self.folder)
        self.registry, self.plugin = registry()
        self.executor = RecordingFailure()
        self.app = create_app(self.config, self.registry, ROOT, executor=self.executor)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def terminal(self, ident):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            job = self.client.get('/api/v1/jobs/' + ident).json()
            if job['status'] in ('failed', 'cancelled', 'completed'):
                return job
            time.sleep(.01)
        self.fail('The deliberately failing executor did not reach a terminal state')

    def test_resume_http_statuses_saved_snapshot_and_get_list_metadata(self):
        sent = dict(deepcopy(SPEC), seed=42, inputs={})
        submitted = self.client.post('/api/v1/jobs', json=sent)
        self.assertEqual(submitted.status_code, 202)
        job = submitted.json()
        captured = self.client.portal.call(self.executor.next_call)
        path = self.folder / 'jobs' / job['id'] / 'request.json'
        self.assertEqual(self.client.post('/api/v1/jobs/' + job['id'] + '/resume').status_code, 409)
        self.assertEqual(self.client.post('/api/v1/jobs/missing/resume').status_code, 404)
        self.client.portal.call(self.executor.release.set)
        failed = self.terminal(job['id'])
        self.assertTrue(failed['can_resume'])
        self.assertEqual(failed['resume_kind'], 'restart')
        self.client.portal.call(self.executor.release.clear)
        checkpoint = committed_checkpoint(Path(captured['output']), captured, self.plugin.describe())
        listed = self.client.get('/api/v1/jobs').json()[0]
        detailed = self.client.get('/api/v1/jobs/' + job['id']).json()
        for public in (listed, detailed):
            self.assertTrue(public['can_resume'])
            self.assertEqual(public['resume_kind'], 'chunks')
            self.assertEqual((public['saved_frames'], public['saved_chunks'], public['saved_steps'], public['total_chunks']), (3, 1, 0, 3))
            self.assertIsNone(public['resume_error'])
        self.config.backends['saved-backend']['config']['snapshot'] = 'Changed current selection'
        resumed_response = self.client.post('/api/v1/jobs/' + job['id'] + '/resume')
        self.assertEqual(resumed_response.status_code, 202)
        resumed = resumed_response.json()
        self.assertEqual((resumed['id'], resumed['seed'], resumed['status']), (job['id'], 42, 'queued'))
        self.assertEqual(resumed['settings'], job['settings'])
        resumed_capture = self.client.portal.call(self.executor.next_call)
        self.assertEqual(resumed_capture['backend'], captured['backend'])
        self.assertEqual(resumed_capture['spec'], captured['spec'])
        self.assertTrue(resumed_capture['resume'])
        self.assertEqual(read_json(path), resumed_capture)
        self.assertTrue((checkpoint.directory / 'chunk-000001.rgb').is_file())
        self.assertEqual(self.client.post('/api/v1/jobs/' + job['id'] + '/resume').status_code, 409)
        self.assertEqual(len(self.executor.calls), 2)

    def test_missing_saved_request_is_a_clear_http_validation_failure(self):
        sent = dict(deepcopy(SPEC), seed=42, inputs={})
        submitted = self.client.post('/api/v1/jobs', json=sent).json()
        self.client.portal.call(self.executor.next_call)
        self.client.portal.call(self.executor.release.set)
        self.terminal(submitted['id'])
        path = self.folder / 'jobs' / submitted['id'] / 'request.json'
        path.unlink()
        public = self.client.get('/api/v1/jobs/' + submitted['id']).json()
        self.assertFalse(public['can_resume'])
        self.assertTrue(public['resume_error'])
        response = self.client.post('/api/v1/jobs/' + submitted['id'] + '/resume')
        self.assertEqual(response.status_code, 400)
        self.assertIn('сохранённый запрос', response.json()['detail'])
        self.assertEqual(len(self.executor.calls), 1)


if __name__ == '__main__':
    unittest.main()

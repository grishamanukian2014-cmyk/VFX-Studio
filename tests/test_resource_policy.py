"""Resource settings, queue and resume contracts; no model weights or inference.

Recording executors deliberately fail: their payloads only verify execution policy
transport. Native operating-system limits are verified in separate tests.
"""
import asyncio
from copy import deepcopy
import json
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
from core.configuration import EngineConfig, read_json
from core.generation_checkpoint import GenerationCheckpoint, validate_resume
from core.jobs import JobService
from core.model_adapter import Frame
from core.registry import BackendRegistry
from core.resource_policy import ResourcePolicy

DEFAULTS = {'ram_limit_gb': 0, 'cpu_percent': 100, 'cpu_threads': 0,
            'turbo_enabled': False, 'turbo_reserve_gb': 2, 'turbo_cpu_target': 95}
SPEC = {'prompt': 'Saved resource test scene', 'negative_prompt': '', 'width': 16,
        'height': 16, 'frames': 6, 'fps': 24, 'steps': 3, 'guidance': 1, 'seed': 42,
        'match_source': False, 'inputs': {}, 'options': {}}


def cleanup_temp_directory(temporary):
    # Windows can briefly retain deleted files after all job tasks have stopped.
    # Retry only its directory-not-empty error and require actual removal.
    for attempt in range(20):
        try:
            temporary.cleanup()
            return
        except OSError as exc:
            if sys.platform != 'win32' or getattr(exc, 'winerror', None) != 145 or attempt == 19:
                raise
            time.sleep(.05)


class MetadataPlugin:
    """Metadata fixture cannot construct or run a model."""
    def __init__(self):
        self.validated = []

    def describe(self):
        return {'name': 'Resource transport test only', 'dimension_multiple': 16,
                'frame_multiple': 1, 'frame_offset': 1, 'default_chunk_frames': 3}

    def validate(self, spec, config):
        self.validated.append(deepcopy(spec))

    def status(self, config):
        return {'available': True, 'fingerprint': 'resource-test-only'}

    def create(self, *args):
        raise AssertionError('Resource tests must not construct an inference adapter')


class RecordingFailure:
    def __init__(self):
        self.started = asyncio.Queue()
        self.release = asyncio.Queue()
        self.calls = []

    async def run(self, payload, folder, on_event):
        snapshot = deepcopy(payload)
        self.calls.append(snapshot)
        self.started.put_nowait(snapshot)
        await self.release.get()
        raise RuntimeError('Deliberate resource lifecycle failure; no inference performed')

    async def next_call(self):
        return await asyncio.wait_for(self.started.get(), 3)


def fixture_config(folder):
    return EngineConfig(folder, Path(sys.executable), 'test-resource', {
        'test-resource': {'provider': 'resource-test-only', 'config': {'snapshot': 'original'}}}, {})


def fixture_registry():
    registry = BackendRegistry()
    plugin = MetadataPlugin()
    registry.register('resource-test-only', plugin)
    return registry, plugin


class ResourceApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.config = fixture_config(self.folder)
        self.registry, self.plugin = fixture_registry()
        self.executor = RecordingFailure()
        self.app = create_app(self.config, self.registry, ROOT, executor=self.executor)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.assertTrue(self.app.state.jobs._runner.done())
        self.assertIsNone(self.app.state.jobs._active)
        cleanup_temp_directory(self.temp)

    def state(self):
        response = self.client.get('/api/v1/resources')
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_defaults_system_metadata_and_update_survive_restart(self):
        state = self.state()
        self.assertEqual(state['settings'], DEFAULTS)
        self.assertIsNone(state['active_job'])
        system = state['system']
        self.assertIs(type(system['logical_cpus']), int)
        self.assertGreaterEqual(system['logical_cpus'], 1)
        for key in ('total_ram_bytes', 'available_ram_bytes'):
            self.assertIs(type(system[key]), int)
            self.assertGreater(system[key], 0)
        for key in ('cpu_limit_supported', 'ram_limit_supported', 'turbo_supported'):
            self.assertIs(type(system[key]), bool)
        updated = dict(DEFAULTS, cpu_threads=1,
                       cpu_percent=50 if system['cpu_limit_supported'] else 100)
        response = self.client.put('/api/v1/resources', json=updated)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['settings'], updated)
        self.assertTrue((self.folder / 'resource-settings.json').is_file())
        self.client.__exit__(None, None, None)
        self.app = create_app(self.config, self.registry, ROOT, executor=self.executor)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()
        self.assertEqual(self.state()['settings'], updated)
        self.assertIsNone(self.state()['active_job'])
        self.assertEqual(self.client.get('/api/v1/jobs').json(), [])

    def test_bad_values_do_not_change_previous_persisted_settings(self):
        state = self.state()
        good = dict(DEFAULTS, cpu_threads=1)
        saved = self.client.put('/api/v1/resources', json=good)
        self.assertEqual(saved.status_code, 200, saved.text)
        disk = (self.folder / 'resource-settings.json').read_bytes()
        invalid = [
            {'cpu_percent': 0}, {'cpu_percent': 101}, {'cpu_percent': 50.5},
            {'cpu_percent': True}, {'cpu_percent': None}, {'cpu_percent': '50'},
            {'cpu_threads': -1}, {'cpu_threads': .5}, {'cpu_threads': True},
            {'cpu_threads': state['system']['logical_cpus'] + 1},
            {'ram_limit_gb': -.5}, {'ram_limit_gb': .124}, {'ram_limit_gb': True},
            {'ram_limit_gb': None}, {'ram_limit_gb': '4'},
            {'ram_limit_gb': state['system']['total_ram_bytes'] / 1024**3 + 1},
            {'turbo_enabled': 1}, {'turbo_enabled': 'true'}, {'turbo_enabled': None},
            {'turbo_reserve_gb': .499}, {'turbo_reserve_gb': -1},
            {'turbo_reserve_gb': True}, {'turbo_reserve_gb': '2'},
            {'turbo_reserve_gb': None}, {'turbo_reserve_gb': 65537},
            {'turbo_cpu_target': 9}, {'turbo_cpu_target': 100},
            {'turbo_cpu_target': 95.5}, {'turbo_cpu_target': True},
            {'turbo_cpu_target': '95'}, {'turbo_cpu_target': None},
            {'unsupported': 1},
        ]
        for changes in invalid:
            with self.subTest(changes=changes):
                response = self.client.put('/api/v1/resources', json=dict(good, **changes))
                self.assertIn(response.status_code, (400, 422), response.text)
                self.assertEqual(self.state()['settings'], good)
                self.assertEqual((self.folder / 'resource-settings.json').read_bytes(), disk)

    def test_positive_ram_budget_and_all_cpu_threads_can_be_saved(self):
        state = self.state()
        if not state['system']['ram_limit_supported']:
            self.skipTest('Resident RAM cap is unavailable on this operating system')
        settings = dict(DEFAULTS, ram_limit_gb=.125)
        response = self.client.put('/api/v1/resources', json=settings)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['settings'], settings)
        self.assertEqual(self.state()['settings'], settings)
        policy = ResourcePolicy(self.folder)
        self.assertEqual(policy.get(), settings)

    def test_unsupported_os_caps_rejected_without_creating_saved_policy(self):
        system = dict(self.state()['system'], cpu_limit_supported=False,
                      ram_limit_supported=False, turbo_supported=False)
        with patch('core.resource_policy.system_resources', return_value=system):
            for settings in (dict(DEFAULTS, cpu_percent=50), dict(DEFAULTS, ram_limit_gb=.125),
                             dict(DEFAULTS, turbo_enabled=True)):
                with self.subTest(settings=settings):
                    response = self.client.put('/api/v1/resources', json=settings)
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(self.state()['settings'], DEFAULTS)
                    self.assertFalse((self.folder / 'resource-settings.json').exists())

    def test_non_finite_ram_rejected_without_persistence(self):
        self.client.put('/api/v1/resources', json=DEFAULTS)
        original = (self.folder / 'resource-settings.json').read_bytes()
        for key in ('ram_limit_gb', 'turbo_reserve_gb'):
            for raw in ('NaN', 'Infinity', '-Infinity'):
                with self.subTest(key=key, value=raw):
                    body = '{"' + key + '":' + raw + ',"cpu_percent":100,"cpu_threads":0}'
                    response = self.client.put('/api/v1/resources', content=body,
                                              headers={'Content-Type': 'application/json'})
                    self.assertIn(response.status_code, (400, 422), response.text)
                    self.assertEqual((self.folder / 'resource-settings.json').read_bytes(), original)

    def test_turbo_persists_without_becoming_a_model_parameter(self):
        state = self.state()
        if not state['system']['turbo_supported']:
            self.skipTest('Adaptive CPU/RAM policy requires Windows')
        settings = dict(DEFAULTS, turbo_enabled=True, turbo_cpu_target=80,
                        turbo_reserve_gb=.5, cpu_threads=1)
        response = self.client.put('/api/v1/resources', json=settings)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['settings'], settings)
        self.assertEqual(ResourcePolicy(self.folder).get(), settings)
        job = self.client.post('/api/v1/jobs', json=SPEC).json()
        captured = self.client.portal.call(self.executor.next_call)
        self.assertEqual(captured['resources'], settings)
        for name in ('spec', 'backend'):
            self.assertNotIn('turbo_enabled', captured[name])
        self.assertNotIn('turbo_enabled', job['settings'])

    def test_turbo_reserve_cannot_exhaust_physical_memory(self):
        system = dict(self.state()['system'], turbo_supported=True, total_ram_bytes=4 * 2**30)
        with patch('core.resource_policy.system_resources', return_value=system):
            for reserve in (4, 4 - .125, 100):
                with self.subTest(reserve=reserve):
                    response = self.client.put('/api/v1/resources',
                        json=dict(DEFAULTS, turbo_enabled=True, turbo_reserve_gb=reserve))
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(self.state()['settings'], DEFAULTS)
            response = self.client.put('/api/v1/resources',
                json=dict(DEFAULTS, turbo_enabled=True, turbo_reserve_gb=3.8))
            self.assertEqual(response.status_code, 200, response.text)

    def test_legacy_policy_and_api_payload_receive_turbo_defaults(self):
        old = {'ram_limit_gb': 0, 'cpu_percent': 100, 'cpu_threads': 1}
        path = self.folder / 'legacy' / 'resource-settings.json'
        path.parent.mkdir()
        path.write_text(json.dumps(old), encoding='utf-8')
        self.assertEqual(ResourcePolicy(path.parent).get(), dict(DEFAULTS, cpu_threads=1))
        response = self.client.put('/api/v1/resources', json=old)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['settings'], dict(DEFAULTS, cpu_threads=1))

    def test_corrupt_legacy_policy_is_not_silently_replaced(self):
        for value in ([], dict(DEFAULTS, turbo_cpu_target=100), dict(DEFAULTS, turbo_enabled=1)):
            with self.subTest(value=value):
                path = self.folder / 'corrupt' / 'resource-settings.json'
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(value), encoding='utf-8')
                with self.assertRaises(ValueError):
                    ResourcePolicy(path.parent)

    def test_resource_api_uses_local_and_server_access_guards(self):
        self.assertEqual(self.client.put('/api/v1/resources', json=DEFAULTS,
            headers={'Origin': 'https://unrelated.example'}).status_code, 403)
        self.assertEqual(self.client.get('/api/v1/resources',
            headers={'Host': 'unrelated.example'}).status_code, 403)
        remote_config = fixture_config(self.folder / 'remote')
        app = create_app(remote_config, self.registry, ROOT, token='resource-test-token',
                         executor=RecordingFailure())
        with TestClient(app) as client:
            self.assertEqual(client.get('/api/v1/resources').status_code, 401)
            self.assertEqual(client.put('/api/v1/resources', json=DEFAULTS).status_code, 401)
            headers = {'Authorization': 'Bearer resource-test-token'}
            self.assertEqual(client.get('/api/v1/resources', headers=headers).status_code, 200)
            response = client.put('/api/v1/resources', json=DEFAULTS, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)

    def test_active_job_visible_and_new_policy_does_not_reconfigure_running_snapshot(self):
        response = self.client.post('/api/v1/jobs', json=SPEC)
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        captured = self.client.portal.call(self.executor.next_call)
        self.assertEqual(self.state()['active_job'], job['id'])
        self.assertEqual(captured['resources'], DEFAULTS)
        new = dict(DEFAULTS, cpu_threads=1)
        changed = self.client.put('/api/v1/resources', json=new)
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertEqual(changed.json()['active_job'], job['id'])
        self.assertEqual(changed.json()['settings'], new)
        request = read_json(self.folder / 'jobs' / job['id'] / 'request.json')
        self.assertEqual(request['resources'], DEFAULTS)
        self.assertNotIn('resources', request['spec'])
        self.assertNotIn('resources', request['backend'])
        self.assertNotIn('resources', job['settings'])
        for spec in self.plugin.validated:
            self.assertNotIn('resources', spec)


class ResourceJobTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.config = fixture_config(self.folder)
        self.registry, self.plugin = fixture_registry()
        self.policy = ResourcePolicy(self.folder)
        self.executor = RecordingFailure()
        self.service = JobService(self.config, self.registry, self.executor,
                                  resource_policy=self.policy)
        await self.service.start()

    async def asyncTearDown(self):
        await asyncio.wait_for(self.service.close(), 3)
        self.assertTrue(self.service._runner.done())
        self.assertIsNone(self.service._active)
        cleanup_temp_directory(self.temp)

    async def terminal(self, ident):
        async def poll():
            while self.service.get(ident)['status'] not in ('completed', 'failed', 'cancelled'):
                await asyncio.sleep(.01)
        await asyncio.wait_for(poll(), 3)

    async def test_queued_jobs_take_policy_at_start_and_running_job_remains_unchanged(self):
        initial = dict(DEFAULTS, cpu_threads=1)
        self.policy.update(initial)
        first = self.service.submit(SPEC, {})
        captured_first = await self.executor.next_call()
        second = self.service.submit(dict(SPEC, prompt='Queued second scene'), {})
        self.assertEqual(self.service.get(second['id'])['status'], 'queued')
        changed = dict(DEFAULTS, cpu_threads=0)
        self.policy.update(changed)
        self.assertEqual(captured_first['resources'], initial)
        self.executor.release.put_nowait(None)
        captured_second = await self.executor.next_call()
        await self.terminal(first['id'])
        self.assertEqual(captured_second['resources'], changed)
        self.assertEqual(captured_second['spec']['prompt'], 'Queued second scene')
        self.assertEqual(captured_first['backend'], captured_second['backend'])
        self.assertNotIn('resources', captured_second['spec'])
        self.assertNotIn('resources', captured_second['backend'])
        disk = read_json(self.folder / 'jobs' / second['id'] / 'request.json')
        self.assertEqual(disk['resources'], changed)

    async def test_resume_can_change_resources_without_invalidating_original_chunk_identity(self):
        initial = dict(DEFAULTS, cpu_threads=1)
        self.policy.update(initial)
        job = self.service.submit(SPEC, {})
        captured = await self.executor.next_call()
        output = Path(captured['output'])
        checkpoint = GenerationCheckpoint(output, captured['spec'], captured['backend'],
                                          self.plugin.describe())
        frame = Frame(16, 16, b'\x12' * 16 * 16 * 3)
        checkpoint.commit(1, [frame] * 3, 'fixture-RGB-only')
        identity = checkpoint.manifest['request_identity']
        rgb = (checkpoint.directory / 'chunk-000001.rgb').read_bytes()
        self.executor.release.put_nowait(None)
        await self.terminal(job['id'])
        changed = dict(DEFAULTS, cpu_threads=0)
        self.policy.update(changed)
        resumed = self.service.resume(job['id'])
        self.assertEqual(resumed['id'], job['id'])
        self.assertEqual(resumed['settings'], job['settings'])
        executed = await self.executor.next_call()
        self.assertEqual(executed['resources'], changed)
        self.assertTrue(executed['resume'])
        self.assertEqual(executed['spec'], captured['spec'])
        self.assertEqual(executed['backend'], captured['backend'])
        summary = validate_resume(output, executed['spec'], executed['backend'],
                                  self.plugin.describe())
        self.assertEqual(summary['completed_chunks'], 1)
        self.assertEqual(read_json(checkpoint.directory / 'manifest.json')['request_identity'], identity)
        self.assertEqual((checkpoint.directory / 'chunk-000001.rgb').read_bytes(), rgb)

    async def test_legacy_job_without_resource_snapshot_resumes_with_current_policy(self):
        job = self.service.submit(SPEC, {})
        captured = await self.executor.next_call()
        self.executor.release.put_nowait(None)
        await self.terminal(job['id'])
        path = self.folder / 'jobs' / job['id'] / 'request.json'
        payload = read_json(path)
        payload.pop('resources', None)
        path.write_text(json.dumps(payload), encoding='utf-8')
        self.policy.update(dict(DEFAULTS, cpu_threads=1))
        self.service.resume(job['id'])
        executed = await self.executor.next_call()
        self.assertEqual(executed['resources'], dict(DEFAULTS, cpu_threads=1))
        self.assertEqual(executed['spec'], captured['spec'])
        self.assertEqual(executed['backend'], captured['backend'])


if __name__ == '__main__':
    unittest.main()

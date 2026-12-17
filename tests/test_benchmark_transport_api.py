"""Benchmark transport only. No test worker/fixture below performs inference."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from api import create_app
from core.configuration import EngineConfig
from core.execution import LocalProcessExecutor
from core.registry import BackendRegistry
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class MetadataOnlyPlugin:
    def describe(self):
        return {'dimension_multiple': 16}
    def validate(self, spec, config):
        pass
    def status(self, config):
        return {'available': True, 'fingerprint': 'METADATA-ONLY-NOT-INFERENCE'}
    def create(self, config, options):
        raise AssertionError('Benchmark transport test must never instantiate inference')


class MetadataOnlyExecutor:
    def __init__(self, events):
        self.events = events
    async def run(self, payload, folder, on_event):
        for event in self.events:
            on_event(deepcopy(event))
        raise RuntimeError('Deliberate metadata-only transport completion; no video generated')


class BenchmarkFileResponseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = EngineConfig(self.root, Path(sys.executable), 'metadata',
                                  {'metadata': {'provider': 'metadata', 'config': {}}}, {})
        self.registry = BackendRegistry()
        self.registry.register('metadata', MetadataOnlyPlugin())
        self.report = {'format': 'vfx-benchmark', 'version': 1, 'status': 'completed',
                       'workload': {'scope': 'METADATA TRANSPORT ONLY'},
                       'wall_seconds': 1, 'stages': {}, 'quality': None}
        executor = MetadataOnlyExecutor([
            {'type': 'benchmark', 'chunk': 1, 'report': self.report},
            {'type': 'benchmark_summary', 'report': {**self.report, 'wall_seconds': 2}},
        ])
        self.app = create_app(self.config, self.registry, ROOT, executor=executor)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temporary.cleanup()

    def submit_and_wait_for_transport(self):
        response = self.client.post('/api/v1/jobs', json={
            'prompt': 'metadata-only test', 'width': 16, 'height': 16,
            'frames': 1, 'match_source': False, 'fps': 16,
            'steps': 1, 'guidance': 1, 'seed': 42})
        self.assertEqual(response.status_code, 202, response.text)
        ident = response.json()['id']
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            job = self.client.get('/api/v1/jobs/'+ident).json()
            if job['status'] == 'failed':
                return job
            time.sleep(.01)
        self.fail('Metadata-only executor did not finish')

    def test_window_and_total_routes_serve_saved_json_with_distinct_contexts(self):
        job = self.submit_and_wait_for_transport()
        window = self.client.get(job['benchmark_url'])
        total = self.client.get(job['benchmark_summary_url'])
        for response in (window, total):
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers['content-type'], 'application/json')
            self.assertEqual(response.headers['cache-control'], 'no-store')
            self.assertEqual(response.json()['workload'], self.report['workload'])
            self.assertIsNone(response.json()['quality'])
        self.assertEqual(window.json()['wall_seconds'], 1)
        self.assertEqual(window.json()['engine_context'],
                         {'job': job['id'], 'window': 1, 'attempt': 1})
        self.assertEqual(total.json()['wall_seconds'], 2)
        self.assertEqual(total.json()['engine_context'],
                         {'job': job['id'], 'attempt': 1, 'scope': 'worker'})
        self.assertEqual(window.json(), json.loads((self.root/'jobs'/job['id']/
                         'benchmarks'/'window-000001.json').read_text(encoding='utf-8')))

    def test_unknown_job_and_missing_reports_return_404_instead_of_server_errors(self):
        job = self.submit_and_wait_for_transport()
        for path in (
            '/api/v1/jobs/'+'f'*32+'/benchmarks/1',
            '/api/v1/jobs/'+'f'*32+'/benchmarks/total/1',
            f"/api/v1/jobs/{job['id']}/benchmarks/2",
            f"/api/v1/jobs/{job['id']}/benchmarks/total/2",
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 404, response.text)

    def test_invalid_indices_reject_and_cannot_select_a_filesystem_path(self):
        job = self.submit_and_wait_for_transport()
        for suffix in ('0', '-1', 'total/0', 'total/-1'):
            with self.subTest(suffix=suffix):
                response = self.client.get(f"/api/v1/jobs/{job['id']}/benchmarks/{suffix}")
                self.assertEqual(response.status_code, 400, response.text)
        for suffix in ('not-a-window', 'total/not-an-attempt'):
            response = self.client.get(f"/api/v1/jobs/{job['id']}/benchmarks/{suffix}")
            self.assertEqual(response.status_code, 422, response.text)


class LargeJSONWorkerProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_subprocess_delivers_100kib_json_line_without_reader_overrun(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            script = folder/'metadata_transport_only.py'
            script.write_text('''"""TEST ONLY: exercise stdout framing; NOT an inference worker."""
import argparse
import json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--request', type=Path, required=True)
args = parser.parse_args()
payload = json.loads(args.request.read_text(encoding='utf-8'))
print(json.dumps({'type': 'benchmark', 'scope': 'TRANSPORT ONLY; NOT INFERENCE',
                  'report': {'padding': 'x'*(100*1024), 'suffix': 'full JSON line received'}}), flush=True)
Path(payload['output']).write_bytes(b'TRANSPORT TEST SENTINEL; THIS IS NOT A VIDEO OR INFERENCE RESULT')
''', encoding='utf-8')
            executor = LocalProcessExecutor(Path(sys.executable), script, {})
            events = []
            await asyncio.wait_for(executor.run({'output': str(folder/'result.mp4')},
                                                folder, events.append), timeout=5)
            self.assertEqual(len(events), 1)
            self.assertEqual(len(events[0]['report']['padding']), 100*1024)
            self.assertEqual(events[0]['report']['suffix'], 'full JSON line received')
            self.assertEqual(events[0]['scope'], 'TRANSPORT ONLY; NOT INFERENCE')
            self.assertIn(b'NOT A VIDEO OR INFERENCE RESULT', (folder/'result.mp4').read_bytes())
            self.assertFalse((folder/'result.partial.mp4').exists())


if __name__ == '__main__':
    unittest.main()

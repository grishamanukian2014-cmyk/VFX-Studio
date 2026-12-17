"""HTTP integration for real committed RGB, without pretending to run inference."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from api import create_app
from composition import create_registry
from core.configuration import EngineConfig
from core.generation_checkpoint import GenerationCheckpoint
from core.model_adapter import Frame
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]


class RealtimeApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.config = EngineConfig(self.folder, Path(sys.executable), 'vace', {'vace': {
            'provider': 'vace_skyreels', 'config': {'checkpoint': str(self.folder / 'missing.safetensors'),
                                               'components': str(self.folder / 'components')}}}, {})
        self.app = create_app(self.config, create_registry(), ROOT)
        self.client = TestClient(self.app, base_url='http://127.0.0.1').__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def upload_video(self, role, level=50):
        path = self.folder / ('fixture-' + role + '.avi')
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 16, (32, 16))
        self.assertTrue(writer.isOpened())
        writer.write(np.full((16, 32, 3), level, dtype='uint8'))
        writer.release()
        response = self.client.post('/api/v1/assets', data={'role': role},
            files={'file': (path.name, path.read_bytes(), 'video/x-msvideo')})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()['id']

    def test_watch_ids_and_prompt_revisions_use_real_imported_assets(self):
        source = self.upload_video('source')
        request = {'prompt': 'a scene', 'inputs': {'source': source}}
        created = self.client.post('/api/v1/input-watches', json=request)
        self.assertEqual(created.status_code, 201, created.text)
        first = created.json()
        self.assertEqual(first['revision'], 1)
        self.assertTrue(first['ready'])
        self.assertFalse(first['active_inference_mutated'])
        self.assertEqual(self.client.get('/api/v1/input-watches/' + first['id']).json()['revision'], 1)
        request['prompt'] = 'edited scene'
        updated = self.client.put('/api/v1/input-watches/' + first['id'], json=request)
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()['revision'], 2)
        self.assertEqual(first['keys']['source_features'], updated.json()['keys']['source_features'])
        self.assertEqual(set(updated.json()['changed_nodes']),
            {'prompt', 'prompt_embeddings', 'denoise', 'decode', 'final_frames'})
        self.assertEqual(self.client.delete('/api/v1/input-watches/' + first['id']).status_code, 204)
        self.assertEqual(self.client.get('/api/v1/input-watches/' + first['id']).status_code, 404)

    def test_depth_replace_invalidates_depth_dependents_and_reuses_text(self):
        source = self.upload_video('source')
        depth = self.upload_video('depth')
        request = {'prompt': 'scene', 'inputs': {'source': source, 'controls': {'depth': depth}}}
        first = self.client.post('/api/v1/input-watches', json=request).json()
        changed = self.upload_video('depth', level=100)
        request['inputs']['controls']['depth'] = changed
        response = self.client.put('/api/v1/input-watches/' + first['id'], json=request)
        self.assertEqual(response.status_code, 200, response.text)
        second = response.json()
        self.assertEqual(first['keys']['prompt_embeddings'], second['keys']['prompt_embeddings'])
        self.assertEqual(first['keys']['source_features'], second['keys']['source_features'])
        self.assertEqual(set(second['changed_nodes']), {'control:depth', 'prepared:control:depth',
            'conditioning', 'denoise', 'decode', 'final_frames'})

    def test_watch_rejects_arbitrary_files_and_wrong_roles(self):
        for value in (str(self.folder / 'outside.mp4'), '../private', 'f' * 32):
            response = self.client.post('/api/v1/input-watches',
                json={'prompt': 'scene', 'inputs': {'source': value}})
            self.assertIn(response.status_code, (400, 404))
        source = self.upload_video('source')
        response = self.client.post('/api/v1/input-watches',
            json={'prompt': 'scene', 'inputs': {'mask': source}, 'width': 32, 'height': 16, 'frames': 1})
        self.assertEqual(response.status_code, 400)

    def test_progressive_endpoint_exposes_final_frames_before_job_completion(self):
        ident = 'd' * 32
        folder = self.folder / 'jobs' / ident
        spec = dict(prompt='fixture', width=32, height=16, frames=17, fps=16, seed=1, steps=2)
        checkpoint = GenerationCheckpoint(folder / 'result.mp4', spec,
            {'provider': 'fixture', 'config': {}},
            {'default_chunk_frames': 17, 'frame_multiple': 4, 'frame_offset': 1})
        self.app.state.jobs._jobs[ident] = {'id': ident, 'status': 'running', 'created': time.time()}
        first = self.client.get('/api/v1/jobs/' + ident + '/progressive')
        self.assertEqual(first.status_code, 200, first.text)
        self.assertFalse(first.json()['available'])
        frames = tuple(Frame(32, 16, bytes([index]) * (32 * 16 * 3)) for index in range(17))
        checkpoint.commit(1, frames, 'fixture')
        response = self.client.get('/api/v1/jobs/' + ident + '/progressive')
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()
        self.assertEqual(state['job_status'], 'running')
        self.assertEqual(state['completed_frames'], 17)
        self.assertEqual(state['latest_frame_url'], '/api/v1/jobs/' + ident + '/frames/16')
        image = self.client.get(state['latest_frame_url'])
        self.assertEqual(image.status_code, 200, image.text[:200] if image.status_code != 200 else '')
        self.assertEqual(image.headers['content-type'], 'image/png')
        decoded = cv2.imdecode(np.frombuffer(image.content, dtype='uint8'), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.tobytes(), frames[-1].pixels)
        self.assertEqual(self.client.get('/api/v1/jobs/' + ident + '/frames/17').status_code, 404)
        self.assertEqual(self.client.get('/api/v1/jobs/' + ident + '/result').status_code, 409)
        self.assertFalse((folder / 'result.mp4').exists())

    def test_nonexistent_jobs_cannot_read_checkpoint_paths(self):
        self.assertEqual(self.client.get('/api/v1/jobs/' + 'f' * 32 + '/progressive').status_code, 404)
        self.assertEqual(self.client.get('/api/v1/jobs/' + 'f' * 32 + '/frames/0').status_code, 404)


if __name__ == '__main__':
    unittest.main()

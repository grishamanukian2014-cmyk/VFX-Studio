"""Checkpoint identity tests; files here are fixtures, never model weights."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from core.generation_checkpoint import GenerationCheckpoint, _fingerprints, validate_resume
from core.model_adapter import Frame


class MutableCacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.weights = self.root/'fixture-model.test'
        self.weights.write_bytes(b'TEST MODEL IDENTITY ONLY; NOT WEIGHTS')
        self.components = self.root/'components'
        self.components.mkdir()
        (self.components/'config.json').write_text('{"fixture": true}', encoding='utf-8')
        self.source = self.root/'source.test'
        self.source.write_bytes(b'TEST INPUT IDENTITY ONLY; NOT A VIDEO')
        self.cache = self.root/'mutable-cache'
        self.offload = self.root/'mutable-offload'
        self.profile = self.root/'mutable-profiling'
        self.spec = {'prompt': 'identity test', 'width': 16, 'height': 16,
                     'frames': 9, 'fps': 16, 'steps': 1, 'guidance': 1, 'seed': 42,
                     'inputs': {'source': str(self.source)}}
        self.capabilities = {'default_chunk_frames': 5, 'frame_multiple': 4, 'frame_offset': 1}
        self.backend = {'provider': 'identity-fixture', 'config': {
            'checkpoint': str(self.weights), 'components': str(self.components),
            'cache_dir': str(self.cache), 'execution': {
                'offload_folder': str(self.offload), 'profiling_dir': str(self.profile)}}}
        self.output = self.root/'result.mp4'

    def test_missing_then_populated_execution_caches_do_not_change_model_fingerprint(self):
        before = _fingerprints(self.spec, self.backend)
        self.assertEqual({record['path'] for record in before['model']},
                         {str(self.weights.resolve()), str(self.components.resolve())})
        for folder in (self.cache, self.offload, self.profile):
            folder.mkdir()
            (folder/'first.test').write_bytes(b'FIRST MUTABLE CACHE ENTRY')
        populated = _fingerprints(self.spec, self.backend)
        self.assertEqual(populated, before)
        for folder in (self.cache, self.offload, self.profile):
            (folder/'first.test').write_bytes(b'CHANGED CACHE CONTENT AND LENGTH')
            (folder/'second.test').write_bytes(b'NEW CACHE ENTRY')
        self.assertEqual(_fingerprints(self.spec, self.backend), before)

    def test_committed_rgb_resumes_after_cache_updates_but_rejects_changed_weights(self):
        checkpoint = GenerationCheckpoint(self.output, self.spec, self.backend, self.capabilities)
        frame = Frame(16, 16, bytes([73])*16*16*3)
        checkpoint.commit(1, (frame,)*5, 'identity-fixture-no-inference')
        identity = checkpoint.manifest['request_identity']
        for folder in (self.cache, self.offload, self.profile):
            folder.mkdir()
            (folder/'updated.test').write_bytes(b'CACHE POPULATED AFTER CHECKPOINT')
        # Source normalization is intentionally omitted: this tests durable
        # identity and stored RGB only, without decoding the fixture input.
        self.assertEqual(validate_resume(self.output, self.spec, self.backend)['completed_frames'], 5)
        with patch('core.resolution.normalize', side_effect=lambda spec, caps: deepcopy(spec)):
            resumed = GenerationCheckpoint(self.output, self.spec, self.backend,
                                           self.capabilities, resume=True)
        self.assertEqual(resumed.manifest['request_identity'], identity)
        self.assertEqual(resumed.last_frame(), frame)
        self.weights.write_bytes(self.weights.read_bytes()+b'ALTERED MODEL')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            validate_resume(self.output, self.spec, self.backend)

    def test_conditioning_file_changes_still_invalidate_recovery(self):
        GenerationCheckpoint(self.output, self.spec, self.backend, self.capabilities)
        before = _fingerprints(self.spec, self.backend)
        self.source.write_bytes(b'CHANGED CONDITIONING FILE CONTENT AND LENGTH')
        self.assertNotEqual(_fingerprints(self.spec, self.backend), before)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            validate_resume(self.output, self.spec, deepcopy(self.backend))


if __name__ == '__main__':
    unittest.main()

"""Durable orchestration checks. Recording adapters below are TEST ONLY, not inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.engine import VFXEngine
from core.generation_checkpoint import (GenerationCheckpoint, checkpoint_directory,
                                        read_checkpoint_summary, validate_resume)
from core.model_adapter import Capabilities, Frame, GenerationResult, Video, VFXModelAdapter
from core.registry import BackendRegistry


class RecordingPlugin:
    """Deterministic small RGB fixtures only; never used by the product registry."""
    def __init__(self):
        self.loads = self.unloads = self.creates = 0
        self.requests = []
        self.contexts = []
        self.fail_seed = None
        self.fail_load = False
        self.prohibit_create = False

    def describe(self):
        return {'dimension_multiple': 16, 'frame_multiple': 4, 'frame_offset': 1,
                'frame_anchors': True, 'default_chunk_frames': 17}

    def validate(self, spec, config):
        pass

    def status(self, config):
        return {'available': True}

    def create(self, config, options):
        if self.prohibit_create:
            raise AssertionError('Complete RGB checkpoints must not instantiate an adapter')
        self.creates += 1
        state = self
        class RecordingAdapter(VFXModelAdapter):
            def capabilities(self):
                return Capabilities('recording-test-only', frozenset(), 0, False, 'NOT inference')
            def validate(self, request):
                pass
            def set_checkpoint_context(self, context):
                state.contexts.append(context)
            def load(self):
                state.loads += 1
                if state.fail_load:
                    raise RuntimeError('Test-only load failure')
            def unload(self):
                state.unloads += 1
            def generate(self, request, progress=None):
                state.requests.append(request)
                if request.seed == state.fail_seed:
                    raise RuntimeError('Test-only interrupted window')
                if progress:
                    progress(request.steps, request.steps)
                frames = tuple(Frame(request.width, request.height,
                    bytes(((request.seed + index * 31 + pixel) % 256)
                          for pixel in range(request.width * request.height * 3)))
                    for index in range(request.frame_count))
                return GenerationResult(Video(frames, request.fps), 'recording-test-only', request.seed)
        return RecordingAdapter()


class GenerationResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'result.mp4'
        self.spec = {'prompt': 'test fixture', 'width': 64, 'height': 48, 'frames': 34,
                     'fps': 30000 / 1001, 'steps': 2, 'guidance': 1, 'seed': 2**63 - 1,
                     'inputs': {}}
        self.backend = {'provider': 'recording', 'config': {}}
        self.plugin = RecordingPlugin()
        registry = BackendRegistry()
        registry.register('recording', self.plugin)
        self.engine = VFXEngine(registry)

    def interrupted(self):
        self.plugin.fail_seed = 0
        with self.assertRaisesRegex(RuntimeError, 'interrupted window'):
            self.engine.generate(self.spec, self.backend, self.output)
        self.plugin.fail_seed = None

    def test_resume_skips_committed_window_and_preserves_raw_anchor_seed_overlap(self):
        self.interrupted()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name('result.partial.mp4').exists())
        self.assertEqual(read_checkpoint_summary(self.output),
            {'completed_frames': 17, 'completed_chunks': 1, 'total_frames': 34, 'total_chunks': 3})
        checkpoint = checkpoint_directory(self.output)
        first_bytes = (checkpoint / 'chunk-000001.rgb').read_bytes()
        self.assertEqual(len(first_bytes), 17 * 64 * 48 * 3)
        first_last = first_bytes[-64 * 48 * 3:]
        self.plugin.requests.clear()
        events = []
        result = self.engine.generate(self.spec, self.backend, self.output, events.append, resume=True)
        self.assertEqual([request.seed for request in self.plugin.requests], [0, 1])
        self.assertEqual(self.plugin.requests[0].anchors[0].image.pixels, first_last)
        second_bytes = (checkpoint / 'chunk-000002.rgb').read_bytes()
        self.assertEqual(self.plugin.requests[1].anchors[0].image.pixels, second_bytes[-64 * 48 * 3:])
        self.assertEqual((checkpoint / 'chunk-000001.rgb').read_bytes(), first_bytes)
        self.assertEqual((result.frame_count, result.fps, result.seed), (34, 30000 / 1001, 2**63 - 1))
        self.assertEqual((self.plugin.loads, self.plugin.unloads), (2, 2))
        capture = cv2.VideoCapture(str(self.output))
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 34)
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 30000 / 1001, places=6)
        finally:
            capture.release()
        commits = [event for event in events if event['type'] == 'checkpoint']
        self.assertEqual([event['completed_frames'] for event in commits], [17, 33, 34])
        self.assertEqual([context['chunk'] for context in self.plugin.contexts], [1, 2, 2, 3])
        self.assertEqual(self.plugin.contexts[-1]['directory'], checkpoint / 'steps')
        self.assertTrue(self.plugin.contexts[-1]['resume'])
        manifest = json.loads((checkpoint / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual([part['seed'] for part in manifest['timeline']['windows']], [2**63 - 1, 0, 1])
        for chunk in manifest['chunks']:
            self.assertEqual(chunk['sha256'], hashlib.sha256((checkpoint / chunk['file']).read_bytes()).hexdigest())

    def test_encoder_failure_retains_all_chunks_and_resume_never_creates_adapter(self):
        class FailedWriter:
            def __init__(self, *args):
                pass
            def __enter__(self):
                raise RuntimeError('Test-only encoder failure')
            def __exit__(self, *args):
                pass
        with patch('core.media.VideoStreamWriter', FailedWriter):
            with self.assertRaisesRegex(RuntimeError, 'encoder failure'):
                self.engine.generate(self.spec, self.backend, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(read_checkpoint_summary(self.output)['completed_frames'], 34)
        self.plugin.prohibit_create = True
        result = self.engine.generate(self.spec, self.backend, self.output, resume=True)
        self.assertEqual(result.backend_id, 'recording-test-only')
        self.assertEqual((self.plugin.loads, self.plugin.unloads, self.plugin.creates), (1, 1, 1))

    def test_checkpoint_exists_before_model_load_and_collision_does_not_erase_it(self):
        self.plugin.fail_load = True
        with self.assertRaisesRegex(RuntimeError, 'load failure'):
            self.engine.generate(self.spec, self.backend, self.output)
        summary = read_checkpoint_summary(self.output)
        self.assertEqual(summary['completed_chunks'], 0)
        manifest = checkpoint_directory(self.output) / 'manifest.json'
        before = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.engine.generate(self.spec, self.backend, self.output)
        self.assertEqual(manifest.read_bytes(), before)
        self.plugin.fail_load = False
        self.engine.generate(self.spec, self.backend, self.output, resume=True)
        self.assertTrue(self.output.is_file())

    def test_changed_request_backend_and_input_or_model_stat_are_rejected_before_load(self):
        source = self.root / 'source.avi'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'FFV1'), self.spec['fps'], (64, 48))
        self.assertTrue(writer.isOpened())
        for index in range(34):
            writer.write(np.full((48, 64, 3), index, dtype='uint8'))
        writer.release()
        reference = self.root / 'reference.png'
        cv2.imwrite(str(reference), np.full((48, 64, 3), 90, dtype='uint8'))
        model = self.root / 'model.safetensors'
        model.write_bytes(b'test weights only')
        components = self.root / 'components'
        components.mkdir()
        component = components / 'config.json'
        component.write_text('{}', encoding='utf-8')
        self.spec['inputs'] = {'source': str(source), 'references': [str(reference)]}
        self.backend['config'] = {'checkpoint': str(model), 'components': str(components)}
        self.interrupted()
        loads = self.plugin.loads
        changed_spec = dict(self.spec, prompt='changed')
        changed_backend = deepcopy(self.backend)
        changed_backend['config']['dtype'] = 'float16'
        for spec, backend in ((changed_spec, self.backend), (self.spec, changed_backend)):
            with self.assertRaisesRegex(ValueError, 'does not match'):
                self.engine.generate(spec, backend, self.output, resume=True)
        self.assertEqual(self.plugin.loads, loads)
        validate_resume(self.output, self.spec, self.backend, self.plugin.describe(), verify_chunks=False)
        for path in (source, reference, model, component):
            original = path.read_bytes()
            path.write_bytes(original + b'changed')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_resume(self.output, self.spec, self.backend, self.plugin.describe(), verify_chunks=False)
            path.write_bytes(original)
            # Restore baseline stat fingerprints for the next isolated mutation.
            manifest = json.loads((checkpoint_directory(self.output) / 'manifest.json').read_text(encoding='utf-8'))
            record = next(item for item in manifest['fingerprints']['inputs'] + manifest['fingerprints']['model']
                          if item['path'] == str(path.resolve()) or any(child['path'] == str(path.resolve())
                              for child in item.get('files', [])))
            record = next((child for child in record.get('files', []) if child['path'] == str(path.resolve())), record)
            import os
            os.utime(path, ns=(path.stat().st_atime_ns, record['mtime_ns']))

    def test_truncated_corrupt_and_missing_committed_rgb_are_rejected(self):
        self.interrupted()
        path = checkpoint_directory(self.output) / 'chunk-000001.rgb'
        original = path.read_bytes()
        for damaged in (original[:-1], bytes([original[0] ^ 1]) + original[1:]):
            path.write_bytes(damaged)
            with self.assertRaisesRegex(ValueError, 'chunk 1 is corrupt'):
                self.engine.generate(self.spec, self.backend, self.output, resume=True)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'chunk 1 is corrupt'):
            validate_resume(self.output, self.spec, self.backend, self.plugin.describe())
        self.assertEqual(self.plugin.loads, 1)

    def test_fast_summary_and_api_validation_do_not_read_rgb_bytes(self):
        self.interrupted()
        original_open = Path.open
        def guarded(path, *args, **kwargs):
            if path.suffix == '.rgb':
                raise AssertionError('Metadata summary must not read large RGB files')
            return original_open(path, *args, **kwargs)
        with patch.object(Path, 'open', guarded):
            self.assertEqual(read_checkpoint_summary(self.output)['completed_chunks'], 1)
            validate_resume(self.output, self.spec, self.backend, self.plugin.describe(), verify_chunks=False)

    def test_orphan_file_is_regenerated_when_manifest_commit_failed(self):
        original_atomic = __import__('core.generation_checkpoint', fromlist=['_atomic_json'])._atomic_json
        def interrupt_manifest(path, value):
            if value['completed_chunks']:
                raise RuntimeError('Test-only manifest commit interruption')
            return original_atomic(path, value)
        with patch('core.generation_checkpoint._atomic_json', interrupt_manifest):
            with self.assertRaisesRegex(RuntimeError, 'manifest commit interruption'):
                self.engine.generate(self.spec, self.backend, self.output)
        self.assertEqual(read_checkpoint_summary(self.output)['completed_chunks'], 0)
        orphan = checkpoint_directory(self.output) / 'chunk-000001.rgb'
        self.assertTrue(orphan.is_file())
        orphan.write_bytes(b'not a committed chunk')
        self.plugin.requests.clear()
        self.engine.generate(self.spec, self.backend, self.output, resume=True)
        self.assertEqual([request.seed for request in self.plugin.requests], [2**63 - 1, 0, 1])
        self.assertEqual(orphan.stat().st_size, 17 * 64 * 48 * 3)

    def test_invalid_manifest_and_uncommitted_partial_files_are_not_reported_complete(self):
        self.assertIsNone(read_checkpoint_summary(self.output))
        checkpoint = GenerationCheckpoint(self.output, self.spec, self.backend, self.plugin.describe())
        (checkpoint.directory / 'chunk-000001.rgb.tmp').write_bytes(b'partial test bytes')
        self.assertEqual(read_checkpoint_summary(self.output)['completed_frames'], 0)
        manifest = checkpoint.directory / 'manifest.json'
        original = manifest.read_bytes()
        manifest.write_bytes(b'{')
        with self.assertRaisesRegex(ValueError, 'manifest cannot be read'):
            read_checkpoint_summary(self.output)
        value = json.loads(original)
        value['completed_frames'] = 17
        manifest.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'committed frame count mismatch'):
            read_checkpoint_summary(self.output)


if __name__ == '__main__':
    unittest.main()

"""CPU orchestration contract tests; recording adapters do NOT run inference."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from core.engine import VFXEngine, _prefetch_headroom
from core.model_adapter import Frame, GenerationResult, Video, VFXModelAdapter
from core.registry import BackendRegistry
from core.timeline import windows

GIB = 1024**3
MIB = 1024**2


class PrefetchAdmissionTests(unittest.TestCase):
    def test_physical_commit_and_worker_limits_all_constrain_prefetch(self):
        sample = {'available_ram_bytes': 8*GIB, 'available_commit_bytes': 6*GIB,
                  'reserve_bytes': GIB, 'resident_limit_bytes': 4*GIB,
                  'resident_bytes': 3*GIB}
        self.assertEqual(_prefetch_headroom(lambda: sample), GIB-256*MIB)
        sample['resident_limit_bytes'] = 0
        self.assertEqual(_prefetch_headroom(lambda: sample), 5*GIB)
        sample['available_ram_bytes'] = 2*GIB
        self.assertEqual(_prefetch_headroom(lambda: sample), GIB)
        sample['reserve_bytes'] = 2*GIB
        self.assertEqual(_prefetch_headroom(lambda: sample), 0)

    def test_missing_invalid_or_critical_telemetry_disables_only_speculation(self):
        for sample in ({}, None, {'available_ram_bytes': True},
                       {'available_ram_bytes': 8*GIB, 'critical': True},
                       {'available_ram_bytes': 8*GIB, 'resident_limit_bytes': GIB},
                       {'available_ram_bytes': 8*GIB, 'available_commit_bytes': float('nan')},
                       {'available_ram_bytes': 8*GIB, 'reserve_bytes': -1}):
            with self.subTest(sample=sample):
                self.assertEqual(_prefetch_headroom(lambda: sample), 0)
        def failed_probe():
            raise OSError('Unavailable resource telemetry')
        self.assertEqual(_prefetch_headroom(failed_probe), 0)


class EnginePrefetchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root/'source.test'
        self.source.write_bytes(b'Only a checkpoint fingerprint; decoder is patched in this unit test.')
        self.output = self.root/'result.mp4'
        self.spec = {'prompt': 'orchestration contract test', 'width': 16, 'height': 16,
                     'frames': 11, 'fps': 16, 'steps': 1, 'guidance': 1, 'seed': 42,
                     'inputs': {'source': str(self.source)}}
        self.state = {'loads': 0, 'unloads': 0, 'configured': [], 'requests': [],
                      'decoded': [], 'exported': [], 'load_hook': lambda: None,
                      'generate_hook': lambda request: None, 'unload_hook': lambda: None,
                      'decode_hook': lambda start: None}
        self.resources = {'available_ram_bytes': 8*GIB, 'available_commit_bytes': 8*GIB,
                          'reserve_bytes': 2*GIB}
        state = self.state
        class RecordingAdapter(VFXModelAdapter):
            def capabilities(self):
                raise AssertionError('This recording adapter is not an inference backend')
            def configure_workload(self, request):
                state['configured'].append(request)
            def load(self):
                state['loads'] += 1
                state['load_hook']()
            def unload(self):
                state['unloads'] += 1
                state['unload_hook']()
            def validate(self, request):
                assert request.frame_count == 5
            def generate(self, request, progress=None):
                state['requests'].append(request)
                state['generate_hook'](request)
                if progress:
                    progress(1, 1)
                frame = Frame(request.width, request.height,
                              bytes([request.seed % 256])*request.width*request.height*3)
                return GenerationResult(Video((frame,)*request.frame_count, request.fps),
                                        'unit-test-not-inference', request.seed)
        class Plugin:
            def describe(self):
                return {'frame_anchors': True, 'default_chunk_frames': 5,
                        'frame_multiple': 4, 'frame_offset': 1}
            def validate(self, spec, config):
                pass
            def status(self, config):
                return {'available': True}
            def create(self, config, options):
                return RecordingAdapter()
        class RecordingWriter:
            def __init__(self, path, width, height, fps):
                self.path, self.count = path, 0
            def __enter__(self):
                return self
            def append(self, frame):
                state['exported'].append(frame.pixels[0])
                self.count += 1
            def __exit__(self, error_type, error, traceback):
                if error_type is None:
                    self.path.write_bytes(b'Unit-test writer only; not a video.')
        def decode(path, width, height, count, fps, *, start_frame, **kwargs):
            state['decoded'].append((start_frame, threading.current_thread().name))
            state['decode_hook'](start_frame)
            return Video(tuple(Frame(width, height, bytes([(start_frame+i) % 256])*width*height*3)
                               for i in range(count)), fps)
        self.registry = BackendRegistry()
        self.registry.register('test', Plugin())
        self.backend = {'provider': 'test', 'config': {}}
        self.patches = [patch('core.resolution.normalize', side_effect=lambda spec, caps: deepcopy(spec)),
                        patch('core.media.read_video', side_effect=decode),
                        patch('core.media.VideoStreamWriter', RecordingWriter)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def engine(self):
        return VFXEngine(self.registry, resource_snapshot=lambda: dict(self.resources))

    def test_one_window_prefetch_overlaps_generation_and_plan_is_lazy(self):
        generating = threading.Event()
        next_decoding = threading.Event()
        def decode_hook(start):
            if start == 4:
                next_decoding.set()
                self.assertTrue(generating.wait(3), 'Next CPU decode did not overlap inference')
        def generate_hook(request):
            if request.seed == 42:
                generating.set()
                self.assertTrue(next_decoding.wait(3), 'No next-window prefetch during inference')
        self.state.update(decode_hook=decode_hook, generate_hook=generate_hook)
        def lazy_plan(*args):
            for ordinal, window in enumerate(windows(*args), 1):
                if ordinal >= 3:
                    self.assertTrue(generating.is_set(), 'Engine materialized all pending windows')
                yield window
        with patch('core.engine.windows', side_effect=lazy_plan):
            result = self.engine().generate(self.spec, self.backend, self.output)
        self.assertEqual(result.frame_count, 11)
        self.assertEqual(self.state['exported'], [42]*5+[43]*4+[44]*2)
        self.assertEqual(self.state['loads'], 1)
        self.assertEqual(self.state['unloads'], 1)
        self.assertEqual(len(self.state['configured']), 1)
        self.assertEqual(self.state['configured'][0].seed, 42)
        self.assertEqual([item[0] for item in self.state['decoded']], [0, 4, 8])
        self.assertTrue(all(name.startswith('vfx-video-prefetch')
                            for _, name in self.state['decoded'][1:]))
        requests = self.state['requests']
        self.assertEqual(requests[0].anchors, ())
        self.assertEqual([(r.anchors[0].index, r.anchors[0].image.pixels[0])
                          for r in requests[1:]], [(0, 42), (0, 43)])
        self.assertEqual([f.pixels[0] for f in requests[-1].source.frames], [8, 9, 10, 10, 10])
        self.assertFalse(any(thread.name.startswith('vfx-video-prefetch')
                             for thread in threading.enumerate()))

    def test_prefetch_admission_uses_ram_after_loading(self):
        self.state['load_hook'] = lambda: self.resources.update(available_ram_bytes=GIB)
        self.engine().generate(self.spec, self.backend, self.output)
        self.assertEqual([start for start, _ in self.state['decoded']], [0, 4, 8])
        self.assertTrue(all(not name.startswith('vfx-video-prefetch')
                            for _, name in self.state['decoded']))
        self.assertEqual(len(self.state['requests']), 3)

    def test_worker_ram_ceiling_prevents_prefetch_despite_free_system_ram(self):
        self.resources.update(resident_limit_bytes=GIB, resident_bytes=GIB-1)
        self.engine().generate(self.spec, self.backend, self.output)
        self.assertTrue(all(not name.startswith('vfx-video-prefetch')
                            for _, name in self.state['decoded']))

    def test_prefetched_decoder_failure_preserves_commit_and_resume_anchors(self):
        def fail_second(start):
            if start == 4:
                raise ValueError('Deliberate prefetch decoder failure')
        self.state['decode_hook'] = fail_second
        with self.assertRaisesRegex(ValueError, 'Deliberate prefetch decoder failure'):
            self.engine().generate(self.spec, self.backend, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.state['unloads'], 1)
        self.assertEqual([r.seed for r in self.state['requests']], [42])
        self.state['decode_hook'] = lambda start: None
        self.state['requests'].clear()
        self.engine().generate(self.spec, self.backend, self.output, resume=True)
        requests = self.state['requests']
        self.assertEqual([r.seed for r in requests], [43, 44])
        self.assertEqual([r.anchors[0].image.pixels[0] for r in requests], [42, 43])
        self.assertEqual(self.state['exported'], [42]*5+[43]*4+[44]*2)
        self.assertEqual(self.state['unloads'], 2)

    def test_primary_failure_survives_unload_and_pending_decoder_is_joined(self):
        decoding = threading.Event()
        decoder_finished = threading.Event()
        def slow_next(start):
            if start == 4:
                decoding.set()
                time.sleep(.03)
                decoder_finished.set()
        def fail_generate(request):
            self.assertTrue(decoding.wait(3))
            raise RuntimeError('Original inference failure')
        def fail_unload():
            raise ValueError('Additional unload failure')
        self.state.update(decode_hook=slow_next, generate_hook=fail_generate, unload_hook=fail_unload)
        with self.assertRaisesRegex(RuntimeError, 'Original inference failure') as raised:
            self.engine().generate(self.spec, self.backend, self.output)
        self.assertTrue(decoder_finished.is_set())
        self.assertEqual(self.state['unloads'], 1)
        self.assertTrue(any('Additional unload failure' in note for note in raised.exception.__notes__))
        self.assertFalse(self.output.exists())
        self.assertFalse(any(thread.name.startswith('vfx-video-prefetch')
                             for thread in threading.enumerate()))


if __name__ == '__main__':
    unittest.main()

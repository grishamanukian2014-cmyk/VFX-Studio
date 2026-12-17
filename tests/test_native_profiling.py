"""Instrumentation plumbing tests; these do not simulate model generation."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from models.vace_skyreels.profiling import NativeProfiler


class DummyMethods:
    def forward(self, value): return value + 1
    def encode(self, value): return value * 2
    def decode(self, value): return value * 3
    def step(self, value): return value - 1
    def _get_t5_prompt_embeds(self, value): return value
    def preprocess_conditions(self, value): return value
    def prepare_video_latents(self, value): return value
    def prepare_masks(self, value): return value
    def prepare_latents(self, value): return value


class FakeEvent:
    records = 0
    def __init__(self, enable_timing): assert enable_timing
    def record(self): type(self).records += 1
    def elapsed_time(self, other): return 4


class NativeProfilingTests(unittest.TestCase):
    def torch_stub(self, cuda=False):
        self.syncs = []
        self.resets = []
        return SimpleNamespace(__version__='unit-test-stub', version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=lambda: cuda, Event=FakeEvent,
                synchronize=lambda: self.syncs.append(1), reset_peak_memory_stats=lambda: self.resets.append(1),
                memory_allocated=lambda: 4, memory_reserved=lambda: 8,
                max_memory_allocated=lambda: 16, max_memory_reserved=lambda: 32, current_device=lambda: 0))

    def pipeline(self):
        value = DummyMethods()
        value.vae = DummyMethods(); value.transformer = DummyMethods(); value.scheduler = DummyMethods()
        return value

    def test_wrappers_keep_results_and_restore_descriptors_without_torch_import(self):
        pipeline = self.pipeline()
        events = []
        with NativeProfiler({'seed': 1}, event=events.append, torch_module=self.torch_stub()) as profile:
            profile.install(pipeline)
            self.assertEqual(pipeline.vae.encode(5), 10)
            self.assertEqual(pipeline.transformer.forward(5), 6)
            self.assertEqual(pipeline.scheduler.step(5), 4)
            profile.record_transfer('cpu_to_cuda', 64)
            profile.annotate('memory_plan', {'mode': 'sequential'})
            self.assertIn('encode', vars(pipeline.vae))
        self.assertNotIn('encode', vars(pipeline.vae))
        self.assertNotIn('forward', vars(pipeline.transformer))
        self.assertEqual(events[0]['report']['stages']['vae_encode']['calls'], 1)
        self.assertIsNone(events[0]['report']['cuda_memory'])
        self.assertEqual(events[0]['report']['metadata']['memory_plan']['mode'], 'sequential')
        self.assertEqual(profile.finish()['status'], 'completed')
        self.assertEqual(len(events), 1)
        with self.assertRaises(RuntimeError): profile.annotate('late', {})

    def test_actual_exception_propagates_with_failed_benchmark(self):
        pipeline = self.pipeline()
        def broken(value): raise RuntimeError('actual method error')
        pipeline.vae.encode = broken
        profile = NativeProfiler(torch_module=self.torch_stub())
        with self.assertRaisesRegex(RuntimeError, 'actual method error'):
            with profile:
                profile.install(pipeline)
                pipeline.vae.encode(1)
        self.assertIs(pipeline.vae.encode, broken)
        self.assertEqual(profile.report()['status'], 'failed')
        self.assertEqual(profile.report()['stages']['vae_encode']['failures'], 1)

    def test_cuda_events_do_not_synchronize_every_operation(self):
        pipeline = self.pipeline()
        with NativeProfiler(cuda_events=True, torch_module=self.torch_stub(cuda=True)) as profile:
            profile.install(pipeline)
            pipeline.vae.encode(1); pipeline.transformer.forward(1)
            self.assertEqual(self.syncs, [])
        self.assertEqual(len(self.syncs), 1)
        self.assertEqual(profile.report()['cuda_stage_intervals']['transformer']['stream_elapsed_ms'], 4)
        self.assertEqual(profile.report()['cuda_memory']['peak_allocated_bytes'], 16)


if __name__ == '__main__': unittest.main()

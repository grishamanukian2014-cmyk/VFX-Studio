import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.benchmark import BenchmarkRecorder, compare_benchmarks, compare_rgb_frames, write_benchmark


class Clock:
    value = 0
    def __call__(self): return self.value


class BenchmarkTests(unittest.TestCase):
    def test_nested_intervals_are_not_summed_and_failures_propagate(self):
        clock = Clock()
        record = BenchmarkRecorder({'seed': 7}, clock=clock)
        with record.span('outer'):
            clock.value = 1
            with record.span('inner'): clock.value = 3
            clock.value = 4
        with self.assertRaisesRegex(RuntimeError, 'real failure'):
            with record.span('failed'):
                clock.value = 5
                raise RuntimeError('real failure')
        report = record.finish()
        self.assertEqual(report['wall_seconds'], 5)
        self.assertEqual(report['stages']['outer']['wall_seconds'], 4)
        self.assertEqual(report['stages']['inner']['wall_seconds'], 2)
        self.assertEqual(report['stages']['failed']['failures'], 1)
        clock.value = 10
        self.assertEqual(record.finish()['wall_seconds'], 5)

    def test_unavailable_samples_are_unknown_and_real_values_aggregate(self):
        record = BenchmarkRecorder()
        record.observe_event({'type': 'resources', 'usage': {'cpu_percent': None}})
        self.assertEqual(record.report()['resource_samples'], {})
        for cpu, utilization, resident in ((20, 10, 200), (60, 70, 100)):
            record.observe_event({'type': 'resources', 'usage': {'cpu_percent': cpu, 'resident_ram_mb': resident},
                'turbo': {'gpus': [{'index': 0, 'utilization_percent': utilization, 'memory_used_mb': 2048}],
                          'torch_memory': {'devices': [{'cuda_index': 0, 'memory_peak_allocated_mb': 512}]}}})
        report = record.report()
        self.assertEqual(report['resource_peaks']['resident_ram_mb'], 200)
        self.assertEqual(report['resource_peaks']['cuda_0_memory_peak_allocated_mb'], 512)
        self.assertEqual(report['resource_samples']['worker_cpu_percent']['arithmetic_mean'], 40)
        self.assertEqual(report['resource_samples']['gpu_0_utilization_percent']['arithmetic_mean'], 40)
        record.observe_event({'usage': {'cpu_percent': float('nan'), 'resident_ram_mb': -4}})
        self.assertEqual(record.report()['resource_samples']['worker_cpu_percent']['count'], 2)

    def test_counters_only_include_explicit_work_and_validate_bytes(self):
        record = BenchmarkRecorder()
        record.counter('cpu_to_cuda', nbytes=64)
        record.counter('cpu_to_cuda', count=2, nbytes=128)
        self.assertEqual(record.report()['counters']['cpu_to_cuda'], {'count': 3, 'bytes': 192})
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError): record.counter('transfer', nbytes=value)

    def test_metadata_is_supported_finite_json_and_isolated_from_callers(self):
        record = BenchmarkRecorder()
        value = {'gpu_hits': 3, 'nested': {'bytes': 64}}
        record.annotate('weight_cache', value)
        value['nested']['bytes'] = 999
        report = record.report()
        self.assertEqual(report['metadata']['weight_cache']['nested']['bytes'], 64)
        report['metadata']['weight_cache']['gpu_hits'] = 999
        self.assertEqual(record.report()['metadata']['weight_cache']['gpu_hits'], 3)
        for invalid in (float('nan'), object(), {'bad': float('inf')}):
            with self.assertRaises(ValueError): record.annotate('invalid', invalid)

    def test_comparison_requires_same_completed_workload(self):
        before = {'workload': {'source_sha256': 'a', 'seed': 7, 'steps': 30}, 'status': 'completed',
                  'wall_seconds': 20, 'resource_peaks': {'resident_ram_mb': 100}}
        after = {**before, 'wall_seconds': 10, 'resource_peaks': {'resident_ram_mb': 80}}
        comparison = compare_benchmarks(before, after)
        self.assertEqual(comparison['speed_ratio'], 2)
        self.assertIsNone(comparison['quality'])
        self.assertEqual(comparison['resource_peak_changes']['resident_ram_mb'], -20)
        for mismatch in ({'workload': None}, {'workload': {'seed': 8}}, {'status': 'failed'}, {'wall_seconds': 0}):
            with self.assertRaises(ValueError): compare_benchmarks(before, {**after, **mismatch})

    def test_raw_rgb_checks_final_pixels_and_reports_no_semantic_claim(self):
        exact = compare_rgb_frames([bytes((0, 5, 255))], [bytes((0, 5, 255))])
        self.assertTrue(exact['exact'])
        self.assertEqual(exact['before_sha256'], exact['after_sha256'])
        changed = compare_rgb_frames([bytes((0, 5, 255))], [bytes((0, 8, 255))])
        self.assertFalse(changed['exact'])
        self.assertEqual(changed['mse_8bit'], 3)
        self.assertEqual(changed['max_absolute_8bit'], 3)
        for left, right in (([], []), ([b'12'], [b'12']), ([b'123'], [b'123456'])):
            with self.assertRaises(ValueError): compare_rgb_frames(left, right)

    def test_report_is_atomic_json_with_no_leftover_temporary_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'nested' / 'benchmark.json'
            write_benchmark(path, BenchmarkRecorder({'seed': 1}).finish())
            self.assertEqual(json.loads(path.read_text())['status'], 'completed')
            self.assertEqual([entry.name for entry in path.parent.iterdir()], ['benchmark.json'])


if __name__ == '__main__': unittest.main()

"""Resource policy tests; OS probes use bounded CPU-only subprocesses, no model."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.resource_limits import (ResourceLimiter, ResourceSettings,
    configure_native_threads, logical_cpu_count, normalize_resource_settings,
    resource_environment, system_resources, _CpuRate, _MemoryCounters,
    _MemoryStatus, _JobAccounting)


class ResourceValidationTests(unittest.TestCase):
    def test_defaults_allow_all_available_cores(self):
        settings = normalize_resource_settings(None)
        self.assertEqual(settings.as_dict(), {'ram_limit_gb': 0, 'cpu_percent': 100, 'cpu_threads': 0,
                         'turbo_enabled': False, 'turbo_reserve_gb': 2, 'turbo_cpu_target': 95})
        self.assertEqual(settings.effective_threads, logical_cpu_count())
        environment = resource_environment(settings)
        for value in environment.values():
            self.assertEqual(value, str(logical_cpu_count()))
        self.assertNotIn('CUDA_VISIBLE_DEVICES', environment)

    def test_explicit_thread_budget(self):
        settings = normalize_resource_settings({'cpu_percent': 25, 'ram_limit_gb': 4, 'cpu_threads': 1})
        self.assertEqual(settings.effective_threads, 1)
        self.assertEqual(resource_environment(settings)['MKL_NUM_THREADS'], '1')

    def test_turbo_uses_available_cores_without_overwriting_manual_policy(self):
        settings = normalize_resource_settings({'turbo_enabled': True, 'cpu_threads': 1,
                                                'cpu_percent': 70, 'turbo_cpu_target': 95})
        self.assertEqual(settings.effective_threads, logical_cpu_count())
        self.assertEqual(resource_environment(settings)['MKL_NUM_THREADS'], str(logical_cpu_count()))
        self.assertEqual(settings.as_dict()['cpu_threads'], 1)
        self.assertEqual(settings.cpu_percent, 70)
        self.assertEqual(normalize_resource_settings(dict(settings.as_dict(), turbo_enabled=False)).effective_threads, 1)

    def test_turbo_cpu_targets_and_memory_reserves_accept_boundaries(self):
        for target in (10, 95, 99):
            self.assertEqual(ResourceSettings(turbo_cpu_target=target).turbo_cpu_target, target)
        for reserve in (.5, 2, 65536):
            self.assertEqual(ResourceSettings(turbo_reserve_gb=reserve).turbo_reserve_gb, reserve)

    def test_invalid_settings_are_rejected(self):
        bad = [True, [], {'other': 1}, {'ram_limit_gb': True}, {'ram_limit_gb': '4'},
               {'ram_limit_gb': float('nan')}, {'ram_limit_gb': float('inf')},
               {'ram_limit_gb': -.5}, {'ram_limit_gb': .01}, {'ram_limit_gb': 65537},
               {'ram_limit_gb': 10 ** 500},
               {'cpu_percent': 0}, {'cpu_percent': 101}, {'cpu_percent': True},
               {'cpu_percent': 25.0}, {'cpu_threads': -1}, {'cpu_threads': False},
               {'cpu_threads': logical_cpu_count() + 1},
               {'turbo_enabled': 1}, {'turbo_enabled': 'true'}, {'turbo_enabled': None},
               {'turbo_reserve_gb': True}, {'turbo_reserve_gb': '2'},
               {'turbo_reserve_gb': float('nan')}, {'turbo_reserve_gb': float('inf')},
               {'turbo_reserve_gb': 10 ** 500}, {'turbo_reserve_gb': .499},
               {'turbo_reserve_gb': 65537}, {'turbo_cpu_target': 9},
               {'turbo_cpu_target': 100}, {'turbo_cpu_target': True},
               {'turbo_cpu_target': 95.0}]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_resource_settings(value)

    def test_windows_structure_layouts_match_native_headers(self):
        self.assertEqual(ctypes.sizeof(_CpuRate), 8)
        self.assertEqual(ctypes.sizeof(_MemoryStatus), 64)
        self.assertEqual(ctypes.sizeof(_JobAccounting), 48)
        self.assertEqual(ctypes.sizeof(_MemoryCounters), 80 if ctypes.sizeof(ctypes.c_void_p) == 8 else 44)

    def test_inventory_and_os_scope_are_explicit(self):
        value = system_resources()
        self.assertGreaterEqual(value['logical_cpus'], 1)
        self.assertIn('total_ram_bytes', value)
        self.assertIn('available_commit_bytes', value)
        self.assertIs(type(value['turbo_supported']), bool)
        self.assertEqual(value['ram_limit_scope'], 'inference_worker_resident_working_set')
        self.assertEqual(value['cpu_limit_scope'], 'inference_worker_and_children')
        if os.name == 'nt':
            self.assertGreater(value['total_ram_bytes'], value['available_ram_bytes'])
            self.assertGreater(value['available_commit_bytes'], 0)

    def test_unsupported_requested_limits_fail_and_restore_environment(self):
        before = os.environ.get('OMP_NUM_THREADS')
        with patch('core.resource_limits.os.name', 'posix'):
            with self.assertRaisesRegex(RuntimeError, 'require Windows'):
                with ResourceLimiter({'cpu_percent': 50}):
                    self.fail('Unsupported policy was silently applied')
            with self.assertRaisesRegex(RuntimeError, 'Windows'):
                with ResourceLimiter({'turbo_enabled': True}):
                    self.fail('Unsupported Turbo policy was silently applied')
            with ResourceLimiter({'cpu_threads': 1}) as limiter:
                self.assertEqual(os.environ['OMP_NUM_THREADS'], '1')
                self.assertFalse(limiter.policy()['ram_limit_applied'])
        self.assertEqual(os.environ.get('OMP_NUM_THREADS'), before)

    def test_worker_opencv_thread_budget_is_applied(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('OpenCV unavailable in test interpreter')
        previous = cv2.getNumThreads()
        try:
            self.assertEqual(configure_native_threads({'cpu_threads': 1}), {'opencv_threads': 1})
        finally:
            cv2.setNumThreads(previous)


@unittest.skipUnless(os.name == 'nt', 'Win32 resource limits require Windows')
class RealWindowsLimitsTests(unittest.TestCase):
    def probe(self, code, timeout=25):
        result = subprocess.run([sys.executable, '-c', code], capture_output=True,
            text=True, encoding='utf-8', timeout=timeout,
            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')},
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_os_rejection_is_not_reported_as_success(self):
        class DeniedApi:
            def GetCurrentProcess(self): return -1
            def CreateJobObjectW(self, attributes, name):
                ctypes.set_last_error(5)
                return None
        previous = os.environ.get('OMP_NUM_THREADS')
        with patch('core.resource_limits._windows_api', return_value=DeniedApi()):
            with self.assertRaisesRegex(RuntimeError, 'Windows error 5'):
                with ResourceLimiter({'cpu_percent': 50, 'cpu_threads': 1}):
                    self.fail('Win32 rejection was silently ignored')
        self.assertEqual(os.environ.get('OMP_NUM_THREADS'), previous)

    def test_cpu_hard_cap_includes_busy_children(self):
        value = self.probe('''
import json, subprocess, sys, time
from core.resource_limits import ResourceLimiter
with ResourceLimiter({'cpu_percent': 2}) as limiter:
    before = limiter.snapshot()
    code = "import time; end=time.monotonic()+3; n=0\\nwhile time.monotonic()<end:\\n for i in range(4096): n+=i"
    children = [subprocess.Popen([sys.executable, '-c', code], creationflags=subprocess.CREATE_NO_WINDOW) for _ in range(3)]
    for child in children:
        if child.wait(timeout=15): raise RuntimeError('CPU probe child failed')
    after = limiter.snapshot()
    policy = limiter.policy()
print(json.dumps({'sample': after, 'policy': policy, 'survived_close': True}))
''')
        self.assertTrue(value['survived_close'])
        self.assertTrue(value['policy']['cpu_limit_applied'])
        sample = value['sample']
        self.assertEqual(sample['cpu_scope'], 'inference_worker_and_children')
        self.assertGreater(sample['cpu_percent'], .1)
        # Accounting/interval granularity and host scheduling require tolerance.
        self.assertLessEqual(sample['cpu_percent'], 3.5)

    def test_hard_resident_cap_allows_larger_virtual_commit(self):
        value = self.probe('''
import json
from core.resource_limits import ResourceLimiter
with ResourceLimiter({'ram_limit_gb': .125}) as limiter:
    blocks = bytearray(256 * 1024 * 1024)
    for i in range(0, len(blocks), 4096): blocks[i] = 1
    sample = limiter.snapshot()
    policy = limiter.policy()
    checksum = sum(blocks[::4096])
print(json.dumps({'sample': sample, 'policy': policy, 'checksum': checksum, 'survived_close': True}))
''', timeout=35)
        self.assertTrue(value['survived_close'])
        self.assertTrue(value['policy']['ram_limit_applied'])
        self.assertEqual(value['checksum'], 65536)
        self.assertLessEqual(value['sample']['resident_ram_mb'], 129)
        self.assertLessEqual(value['sample']['peak_resident_ram_mb'], 129)
        self.assertGreater(value['sample']['private_commit_mb'], 256)


if __name__ == '__main__':
    unittest.main()

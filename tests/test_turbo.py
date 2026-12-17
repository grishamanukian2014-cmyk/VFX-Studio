"""Adaptive policy traces and bounded Windows probes; no model or fake inference."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.resource_limits import ResourceLimiter, ResourceSettings, GIB, _PerformanceInfo
from core.turbo import TurboController, TurboGovernor


def system(cpu=60, ram=8, commit=16):
    return {'system_cpu_percent': cpu, 'available_ram_gb': ram,
            'available_commit_gb': commit, 'total_ram_gb': 32}


def usage(cpu=60, resident=8192):
    return {'cpu_percent': cpu, 'resident_ram_mb': resident}


class TurboControllerTests(unittest.TestCase):
    def test_all_cores_can_reach_95_when_useful_work_is_available(self):
        controller = TurboController({'turbo_enabled': True, 'cpu_threads': 1})
        result = controller.update(system(cpu=95), usage(cpu=95))
        self.assertEqual(result.cpu_ceiling_percent, 95)
        self.assertEqual(result.state, 'running')
        self.assertFalse(result.critical)

    def test_other_program_cpu_reduces_quota_and_recovers_gradually(self):
        controller = TurboController({'turbo_enabled': True})
        reduced = controller.update(system(cpu=97), usage(cpu=40))
        self.assertEqual(reduced.cpu_ceiling_percent, 38)  # 57% belongs to others.
        recovered = controller.update(system(cpu=40), usage(cpu=40))
        self.assertEqual(recovered.cpu_ceiling_percent, 41)
        for _ in range(30):
            recovered = controller.update(system(cpu=90), usage(cpu=90))
        self.assertEqual(recovered.cpu_ceiling_percent, 95)

    def test_manual_ceiling_remains_strict_for_every_update(self):
        controller = TurboController({'turbo_enabled': True, 'cpu_percent': 25, 'turbo_cpu_target': 80})
        for total, worker in ((1, 1), (50, 50), (95, 10), (10, 10)) * 10:
            result = controller.update(system(cpu=total), usage(cpu=worker))
            self.assertLessEqual(result.cpu_ceiling_percent, 25)
            self.assertGreaterEqual(result.cpu_ceiling_percent, 1)

    def test_ram_and_commit_pressure_are_independent(self):
        for sample in (system(ram=1), system(commit=1)):
            with self.subTest(sample=sample):
                controller = TurboController({'turbo_enabled': True})
                result = controller.update(sample, usage())
                self.assertEqual(result.state, 'memory_pressure')
                self.assertLessEqual(result.cpu_ceiling_percent, 25)
                self.assertFalse(result.critical)
        for sample in (system(ram=.1), system(commit=.1)):
            result = TurboController({'turbo_enabled': True}).update(sample, usage())
            self.assertTrue(result.critical)
            self.assertEqual(result.cpu_ceiling_percent, 1)

    def test_critical_recovery_has_hysteresis(self):
        controller = TurboController({'turbo_enabled': True})
        self.assertTrue(controller.update(system(commit=.4), usage()).critical)
        self.assertTrue(controller.update(system(commit=.6), usage()).critical)
        self.assertFalse(controller.update(system(commit=.8), usage()).critical)

    def test_resident_budget_keeps_reserve_and_respects_manual_limit(self):
        controller = TurboController({'turbo_enabled': True, 'turbo_reserve_gb': 3})
        result = controller.update(system(ram=6), usage(resident=4096))
        self.assertEqual(result.resident_ceiling_bytes, 7 * GIB)
        limited = TurboController({'turbo_enabled': True, 'ram_limit_gb': 2})
        self.assertEqual(limited.update(system(), usage()).resident_ceiling_bytes, 2 * GIB)
        result = controller.update(system(ram=0), usage(resident=128))
        self.assertEqual(result.resident_ceiling_bytes, GIB // 8)

    def test_idle_gpu_or_disk_stage_does_not_create_extra_work(self):
        controller = TurboController({'turbo_enabled': True})
        result = controller.update(system(cpu=2), usage(cpu=1))
        self.assertEqual(result.cpu_ceiling_percent, 94)
        self.assertEqual(result.reason, 'cpu_headroom')
        self.assertFalse(hasattr(controller, 'generate'))

    def test_missing_or_invalid_telemetry_is_rejected(self):
        for changes in ({'available_ram_gb': None}, {'available_commit_gb': float('nan')},
                        {'total_ram_gb': -1}, {'system_cpu_percent': float('inf')}):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                TurboController({'turbo_enabled': True}).update(dict(system(), **changes), usage())

    def test_performance_structure_matches_windows_headers(self):
        self.assertEqual(ctypes.sizeof(_PerformanceInfo), 104 if ctypes.sizeof(ctypes.c_void_p) == 8 else 56)


class TraceLimiter:
    def __init__(self, samples, *, fail_after=None):
        self.settings = ResourceSettings(turbo_enabled=True)
        self.samples = samples
        self.sample_index = 0
        self.fail_after = fail_after
        self.cpu = 95
        self.ram = 30 * GIB
        self.updates = []

    def system_snapshot(self):
        if self.fail_after is not None and self.sample_index >= self.fail_after:
            raise RuntimeError('Deliberate telemetry failure')
        sample = self.samples[min(self.sample_index, len(self.samples) - 1)]
        self.sample_index += 1
        return sample

    def snapshot(self): return usage()
    def policy(self):
        return {'current_cpu_ceiling_percent': self.cpu, 'current_resident_ceiling_gb': self.ram / GIB}
    def set_cpu_ceiling(self, percent):
        self.cpu = percent
        self.updates.append(('cpu', percent))
    def set_resident_ceiling(self, byte_count):
        self.ram = byte_count
        self.updates.append(('ram', byte_count))


class TurboGovernorTests(unittest.TestCase):
    def test_stale_gpu_sample_is_unknown_while_cpu_feedback_continues(self):
        events = []
        governor = TurboGovernor(TraceLimiter([system()]), events.append)
        governor._gpu_sample = {'gpus': [{'utilization_percent': 99}], 'sampled_at': 1}
        governor._gpu_sample_time = time.monotonic() - 20
        governor._tick()
        self.assertEqual(events[-1]['turbo']['gpus'], [])
        self.assertIn('stale', events[-1]['turbo']['gpu_telemetry_error'])
        self.assertEqual(events[-1]['turbo']['state'], 'running')

    def test_blocked_optional_gpu_query_does_not_block_cpu_feedback(self):
        release = threading.Event()
        class PendingGpu:
            def read(self):
                release.wait(4)
                return {'gpus': [], 'scope': 'total_device_all_processes', 'sampled_at': time.time()}
            def close(self): return None
        events = []
        limiter = TraceLimiter([system(cpu=99)] * 20)
        with patch('core.gpu_telemetry.GpuTelemetryReader', PendingGpu):
            try:
                with TurboGovernor(limiter, events.append, interval=.01) as governor:
                    time.sleep(.06)
                    governor.boundary()
                    self.assertGreaterEqual(len(events), 3)
                    self.assertLess(limiter.cpu, 95)
                self.assertFalse(governor._thread.is_alive())
                self.assertTrue(governor._gpu_thread.is_alive())
                self.assertIn('still pending', events[-1]['turbo']['gpu_telemetry_error'])
            finally:
                release.set()
                governor._gpu_thread.join(timeout=1)

    def test_limits_are_not_restored_while_cpu_monitor_is_alive(self):
        limiter = ResourceLimiter()
        class LiveThread:
            def is_alive(self): return True
        limiter._monitor_thread = LiveThread()
        with self.assertRaisesRegex(RuntimeError, 'resource limits retained'):
            limiter.close()
        # Handles/environment were not touched; ordinary cleanup is possible
        # after the controller is known to have finished.
        limiter._monitor_thread = None
        limiter.close()

    def test_critical_boundary_waits_and_resumes_without_killing_any_process(self):
        events = []
        limiter = TraceLimiter([system(commit=.1), system(commit=.1), system()])
        with TurboGovernor(limiter, events.append, interval=.02, wait_timeout=1) as governor:
            governor.boundary()
            self.assertFalse(governor._waiting)
        self.assertTrue(any(e['turbo']['state'] == 'waiting' for e in events))
        self.assertEqual(events[-1]['turbo']['state'], 'stopped')
        self.assertTrue(any(kind == 'cpu' and value == 1 for kind, value in limiter.updates))

    def test_critical_timeout_reports_recoverable_error(self):
        limiter = TraceLimiter([system(commit=.1)])
        with TurboGovernor(limiter, lambda e: None, interval=.01, wait_timeout=.04) as governor:
            with self.assertRaisesRegex(RuntimeError, 'продолжите задачу из истории'):
                governor.boundary()

    def test_monitor_error_throttles_then_fails_at_boundary(self):
        events = []
        limiter = TraceLimiter([system()], fail_after=1)
        with TurboGovernor(limiter, events.append, interval=.01) as governor:
            time.sleep(.04)
            with self.assertRaisesRegex(RuntimeError, 'монитор ресурсов остановлен'):
                governor.boundary()
        self.assertEqual(limiter.cpu, 1)
        self.assertTrue(any(e['turbo']['state'] == 'error' for e in events))

    def test_disabled_mode_starts_no_monitor_and_changes_nothing(self):
        limiter = TraceLimiter([system()])
        limiter.settings = ResourceSettings()
        with TurboGovernor(limiter, lambda e: self.fail('Disabled Turbo emitted an event')) as governor:
            governor.boundary()
        self.assertEqual(limiter.updates, [])
        self.assertEqual(limiter.sample_index, 0)


@unittest.skipUnless(os.name == 'nt', 'Windows-only adaptive limits')
class RealTurboWindowsTests(unittest.TestCase):
    def test_live_job_quota_changes_priority_and_restore(self):
        code = '''
import ctypes,json,subprocess,sys,time
from core.resource_limits import ResourceLimiter,_windows_api,_CpuRate,SIZE_T,DWORD
from core.turbo import TurboGovernor
api=_windows_api();process=api.GetCurrentProcess()
def working_set():
    lo,hi,flags=SIZE_T(),SIZE_T(),DWORD()
    assert api.GetProcessWorkingSetSizeEx(process,ctypes.byref(lo),ctypes.byref(hi),ctypes.byref(flags))
    return [lo.value,hi.value,flags.value]
before_priority=api.GetPriorityClass(process);before_ram=working_set();events=[]
with ResourceLimiter({'turbo_enabled':True,'cpu_percent':6,'turbo_cpu_target':95}) as limiter:
    assert api.GetPriorityClass(process)==0x4000
    assert limiter.policy()['effective_cpu_threads']>=1
    with TurboGovernor(limiter,events.append,interval=.1) as governor:
        code="import time;end=time.monotonic()+.7\\nwhile time.monotonic()<end: sum(range(1024))"
        children=[subprocess.Popen([sys.executable,'-c',code],creationflags=subprocess.CREATE_NO_WINDOW) for _ in range(2)]
        for child in children: assert child.wait(timeout=5)==0
        governor.boundary()
    rates=[]
    for percent in [2,4,1]:
        limiter.set_cpu_ceiling(percent)
        actual=_CpuRate()
        assert api.QueryInformationJobObject(limiter._job,15,ctypes.byref(actual),ctypes.sizeof(actual),None)
        rates.append(actual.rate)
    sample=limiter.system_snapshot();effective=limiter.policy()
assert api.GetPriorityClass(process)==before_priority
assert working_set()==before_ram
print(json.dumps({'rates':rates,'events':events,'system':sample,'effective':effective,'restored':True}))
'''
        run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
            encoding='utf-8', timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')})
        self.assertEqual(run.returncode, 0, run.stderr)
        value = json.loads(run.stdout)
        self.assertEqual(value['rates'], [200, 400, 100])
        self.assertTrue(value['restored'])
        self.assertTrue(value['effective']['cpu_limit_applied'])
        live = [e['turbo'] for e in value['events'] if e['turbo']['state'] != 'stopped']
        self.assertGreaterEqual(len(live), 2)
        self.assertTrue(any(t['system_cpu_percent'] is not None for t in live))
        for t in live:
            self.assertLessEqual(t['cpu_ceiling_percent'], 6)
            self.assertGreater(t['available_commit_gb'], 0)


if __name__ == '__main__': unittest.main()

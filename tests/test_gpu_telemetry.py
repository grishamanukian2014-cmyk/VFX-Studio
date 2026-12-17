"""Driver ABI, partial failures and optional allocator telemetry; no inference."""
import ctypes
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.gpu_telemetry import GpuTelemetryReader, loaded_torch_memory, _Memory, _Utilization, MIB


def write(pointer, value, kind):
    ctypes.cast(pointer, ctypes.POINTER(kind))[0] = value


class Function:
    def __init__(self, callback):
        self.callback, self.calls = callback, 0

    def __call__(self, *arguments):
        self.calls += 1
        return self.callback(*arguments)


class Library:
    def __init__(self, count=2, failure=None):
        self.failure = failure or {}

        def operation(name, callback):
            def invoke(*arguments):
                code = self.failure.get(name, 0)
                return code if code else callback(*arguments) or 0
            setattr(self, name, Function(invoke))

        operation('nvmlInit_v2', lambda: 0)
        operation('nvmlShutdown', lambda: 0)
        operation('nvmlDeviceGetCount_v2', lambda pointer: write(pointer, count, ctypes.c_uint))
        operation('nvmlDeviceGetHandleByIndex_v2', lambda index, pointer:
                  write(pointer, 100 + index, ctypes.c_void_p))
        operation('nvmlDeviceGetName', lambda handle, buffer, length:
                  setattr(buffer, 'value', f'NVIDIA Test {handle.value - 100}'.encode()))
        operation('nvmlDeviceGetUtilizationRates', lambda handle, pointer:
                  write(pointer, _Utilization(20 + handle.value - 100, 70), _Utilization))
        operation('nvmlDeviceGetMemoryInfo', lambda handle, pointer:
                  write(pointer, _Memory(4096 * MIB, 3072 * MIB, 1024 * MIB), _Memory))
        self.nvmlErrorString = Function(lambda code: b'Not supported' if code == 3 else b'Test failure')


class GpuTelemetryTests(unittest.TestCase):
    def test_abi_matches_unversioned_nvml_memory_and_utilization(self):
        self.assertEqual(ctypes.sizeof(_Memory), 24)
        self.assertEqual(_Memory.total.offset, 0)
        self.assertEqual(_Memory.free.offset, 8)
        self.assertEqual(_Memory.used.offset, 16)
        self.assertEqual(ctypes.sizeof(_Utilization), 8)

    def test_all_devices_units_scope_and_balanced_lifetime(self):
        library = Library()
        with patch('core.gpu_telemetry._load_nvml', return_value=library) as loader:
            reader = GpuTelemetryReader()
            self.assertEqual(loader.call_count, 0)
            value = reader.read()
            again = reader.read()
            self.assertTrue(value['available'])
            self.assertEqual(value['scope'], 'total_device_all_processes')
            self.assertIsNone(value['telemetry_error'])
            self.assertEqual(len(value['gpus']), 2)
            self.assertEqual(value['gpus'][1], {'index': 1, 'name': 'NVIDIA Test 1',
                'utilization_percent': 21, 'memory_used_mb': 1024, 'memory_total_mb': 4096,
                'telemetry_error': None})
            self.assertGreaterEqual(again['sampled_at'], value['sampled_at'])
            self.assertEqual(library.nvmlInit_v2.calls, 1)
            self.assertIs(library.nvmlDeviceGetMemoryInfo.restype, ctypes.c_int)
            self.assertIsNone(reader.close())
            self.assertIsNone(reader.close())
            self.assertEqual(library.nvmlShutdown.calls, 1)
            closed = reader.read()
            self.assertFalse(closed['available'])
            self.assertIn('closed', closed['telemetry_error'])
            self.assertEqual(library.nvmlInit_v2.calls, 1)

    def test_library_absence_is_unknown_not_zero_or_a_fatal_error(self):
        with patch('core.gpu_telemetry._load_nvml', side_effect=OSError('Driver library absent')) as loader:
            with GpuTelemetryReader() as reader:
                for _ in range(2):
                    value = reader.read()
                    self.assertFalse(value['available'])
                    self.assertEqual(value['gpus'], [])
                    self.assertIn('Driver library absent', value['telemetry_error'])
            self.assertEqual(loader.call_count, 1)

    def test_failed_init_is_not_shutdown(self):
        library = Library(failure={'nvmlInit_v2': 9})
        with patch('core.gpu_telemetry._load_nvml', return_value=library):
            with GpuTelemetryReader() as reader:
                value = reader.read()
        self.assertIn('NVML error 9', value['telemetry_error'])
        self.assertFalse(value['available'])
        self.assertEqual(library.nvmlShutdown.calls, 0)

    def test_unsupported_utilization_keeps_actual_memory_and_name(self):
        library = Library(failure={'nvmlDeviceGetUtilizationRates': 3})
        with patch('core.gpu_telemetry._load_nvml', return_value=library):
            with GpuTelemetryReader() as reader:
                value = reader.read()
        gpu = value['gpus'][0]
        self.assertIsNone(gpu['utilization_percent'])
        self.assertEqual(gpu['memory_used_mb'], 1024)
        self.assertEqual(gpu['name'], 'NVIDIA Test 0')
        self.assertIn('Not supported', gpu['telemetry_error'])
        self.assertIn('GPU 0', value['telemetry_error'])

    def test_device_handle_failure_isolated_and_unknown(self):
        library = Library(count=1, failure={'nvmlDeviceGetHandleByIndex_v2': 15})
        with patch('core.gpu_telemetry._load_nvml', return_value=library):
            with GpuTelemetryReader() as reader:
                value = reader.read()
        gpu = value['gpus'][0]
        self.assertIsNone(gpu['memory_total_mb'])
        self.assertIsNone(gpu['utilization_percent'])
        self.assertIn('NVML error 15', value['telemetry_error'])

    def test_sentinel_values_are_unknown_instead_of_huge_or_clamped_values(self):
        library = Library(count=1)
        library.nvmlDeviceGetUtilizationRates = Function(lambda handle, pointer:
            write(pointer, _Utilization(0xffffffff, 0), _Utilization) or 0)
        library.nvmlDeviceGetMemoryInfo = Function(lambda handle, pointer:
            write(pointer, _Memory(4096 * MIB, 0, 0xffffffffffffffff), _Memory) or 0)
        with patch('core.gpu_telemetry._load_nvml', return_value=library):
            with GpuTelemetryReader() as reader:
                value = reader.read()
        gpu = value['gpus'][0]
        self.assertIsNone(gpu['utilization_percent'])
        self.assertIsNone(gpu['memory_used_mb'])
        self.assertIsNone(gpu['memory_total_mb'])
        self.assertIn('invalid', gpu['telemetry_error'])

    def test_count_failure_and_zero_devices_are_distinguished(self):
        for count, failure, expected_error in ((0, {}, None), (1, {'nvmlDeviceGetCount_v2': 3}, 'NVML error 3')):
            with self.subTest(count=count, failure=failure):
                library = Library(count, failure)
                with patch('core.gpu_telemetry._load_nvml', return_value=library):
                    with GpuTelemetryReader() as reader:
                        value = reader.read()
                self.assertEqual(value['gpus'], [])
                if expected_error:
                    self.assertFalse(value['available'])
                    self.assertIn(expected_error, value['telemetry_error'])
                else:
                    self.assertTrue(value['available'])
                    self.assertIsNone(value['telemetry_error'])
                self.assertEqual(library.nvmlShutdown.calls, 1)

    def test_shutdown_error_does_not_mask_an_inference_exception(self):
        library = Library(failure={'nvmlShutdown': 3})
        with patch('core.gpu_telemetry._load_nvml', return_value=library):
            reader = GpuTelemetryReader()
            with self.assertRaisesRegex(KeyError, 'inference error'):
                with reader:
                    reader.read()
                    raise KeyError('inference error')
            self.assertIn('NVML error 3', reader.close())
            self.assertIn('shutdown', reader.read()['telemetry_error'])
        self.assertEqual(library.nvmlShutdown.calls, 1)

    def test_existing_torch_is_never_imported_or_cuda_initialized(self):
        with patch.dict(sys.modules, {'torch.cuda': None}):
            value = loaded_torch_memory()
        self.assertFalse(value['available'])
        cuda = SimpleNamespace(is_initialized=Mock(return_value=False),
            device_count=Mock(side_effect=AssertionError('CUDA enumeration/init is forbidden')),
            memory_allocated=Mock(side_effect=AssertionError('CUDA allocation is forbidden')))
        with patch.dict(sys.modules, {'torch.cuda': cuda}):
            value = loaded_torch_memory()
        self.assertFalse(value['available'])
        cuda.device_count.assert_not_called()
        cuda.memory_allocated.assert_not_called()

    def test_loaded_allocator_reports_cuda_indices_separately_and_catches_failure(self):
        cuda = SimpleNamespace(is_initialized=lambda: True, device_count=lambda: 2,
            memory_allocated=lambda index: (index + 1) * 128 * MIB,
            memory_reserved=lambda index: (index + 1) * 256 * MIB,
            max_memory_allocated=lambda index: (index + 1) * 192 * MIB,
            max_memory_reserved=lambda index: (index + 1) * 320 * MIB)
        with patch.dict(sys.modules, {'torch.cuda': cuda}):
            value = loaded_torch_memory()
        self.assertTrue(value['available'])
        self.assertEqual(value['scope'], 'inference_worker_torch_allocator')
        self.assertEqual(value['devices'][1], {'cuda_index': 1,
            'memory_allocated_mb': 256, 'memory_reserved_mb': 512,
            'memory_peak_allocated_mb': 384, 'memory_peak_reserved_mb': 640})
        cuda.memory_allocated = Mock(side_effect=RuntimeError('allocator unavailable'))
        with patch.dict(sys.modules, {'torch.cuda': cuda}):
            value = loaded_torch_memory()
        self.assertFalse(value['available'])
        self.assertIn('allocator unavailable', value['telemetry_error'])

    def test_actual_driver_read_if_available(self):
        with GpuTelemetryReader() as reader:
            value = reader.read()
        if not value['available'] or not value['gpus']:
            self.skipTest(value['telemetry_error'] or 'No NVIDIA devices')
        self.assertGreater(value['sampled_at'], 0)
        for gpu in value['gpus']:
            if gpu['utilization_percent'] is not None:
                self.assertGreaterEqual(gpu['utilization_percent'], 0)
                self.assertLessEqual(gpu['utilization_percent'], 100)
            if gpu['memory_total_mb'] is not None:
                self.assertGreater(gpu['memory_total_mb'], 0)
                self.assertLessEqual(gpu['memory_used_mb'], gpu['memory_total_mb'])


if __name__ == '__main__':
    unittest.main()

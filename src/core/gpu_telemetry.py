"""Optional, read-only NVIDIA telemetry from the installed driver library.

NVML reports the whole device, including other applications. PyTorch allocator
statistics, when CUDA is already initialized in this process, are separate and
use CUDA logical indices; CUDA_VISIBLE_DEVICES can remap their order. This
module never imports PyTorch, initializes CUDA, or changes GPU settings.

Primary API references:
https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html
https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlInitializationAndCleanup.html
"""
import ctypes
from pathlib import Path
import os
import sys
import threading
import time

MIB = 1024 ** 2


class _Utilization(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ('total', 'free', 'used')]


def _load_nvml():
    """Load only the existing driver library; never install or download it."""
    if sys.platform == 'win32':
        # Use explicit locations, not the current directory or an arbitrary DLL
        # found on PATH. Older drivers install NVML alongside nvidia-smi.
        candidates = [Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32' / 'nvml.dll']
        for key in ('ProgramW6432', 'ProgramFiles'):
            base = os.environ.get(key)
            if base:
                candidates.append(Path(base) / 'NVIDIA Corporation' / 'NVSMI' / 'nvml.dll')
        errors = []
        for path in dict.fromkeys(candidates):
            if path.is_file():
                try:
                    # NVML exports C functions. CDLL also uses the right calling
                    # convention for a 32-bit host; WinDLL would use stdcall.
                    return ctypes.CDLL(str(path))
                except OSError as exc:
                    errors.append(f'{path}: {exc}')
        raise OSError('; '.join(errors) or 'Installed NVIDIA nvml.dll was not found')
    if sys.platform.startswith('linux'):
        from ctypes.util import find_library
        name = find_library('nvidia-ml')
        if name:
            return ctypes.CDLL(name)
        raise OSError('Installed NVIDIA libnvidia-ml was not found')
    raise OSError('NVML telemetry is unavailable on this platform')


def loaded_torch_memory():
    """Read an existing CUDA allocator without importing or initializing CUDA."""
    result = {'available': False, 'scope': 'inference_worker_torch_allocator',
              'devices': [], 'telemetry_error': None}
    cuda = sys.modules.get('torch.cuda')
    if cuda is None:
        return result
    try:
        if not cuda.is_initialized():
            return result
        for index in range(cuda.device_count()):
            result['devices'].append({'cuda_index': index,
                'memory_allocated_mb': round(cuda.memory_allocated(index) / MIB, 2),
                'memory_reserved_mb': round(cuda.memory_reserved(index) / MIB, 2),
                'memory_peak_allocated_mb': round(cuda.max_memory_allocated(index) / MIB, 2),
                'memory_peak_reserved_mb': round(cuda.max_memory_reserved(index) / MIB, 2)})
        result['available'] = True
    except Exception as exc:
        result['telemetry_error'] = f'PyTorch CUDA allocator telemetry: {exc}'
    return result


class GpuTelemetryReader:
    """One NVML init/shutdown lifetime. Failures are reported, never propagated.

    Call read() at the caller's chosen cadence (the governor uses five seconds),
    then close(). Missing GPU telemetry does not disable CPU/RAM protection.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._library = None
        self._initialized = self._attempted = self._closed = False
        self._initialization_error = self._close_error = None

    def _call(self, name, *arguments):
        code = getattr(self._library, name)(*arguments)
        if code:
            detail = None
            error_string = getattr(self._library, 'nvmlErrorString', None)
            if error_string is not None:
                try:
                    value = error_string(code)
                    detail = value.decode('utf-8', errors='replace') if value else None
                except Exception:
                    pass
            suffix = f': {detail}' if detail else ''
            raise RuntimeError(f'{name} returned NVML error {code}{suffix}')

    def _initialize(self):
        if self._attempted:
            return
        self._attempted = True
        try:
            self._library = _load_nvml()
            signatures = {
                'nvmlInit_v2': [], 'nvmlShutdown': [],
                'nvmlDeviceGetCount_v2': [ctypes.POINTER(ctypes.c_uint)],
                'nvmlDeviceGetHandleByIndex_v2': [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
                'nvmlDeviceGetUtilizationRates': [ctypes.c_void_p, ctypes.POINTER(_Utilization)],
                'nvmlDeviceGetMemoryInfo': [ctypes.c_void_p, ctypes.POINTER(_Memory)],
                'nvmlDeviceGetName': [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_uint],
            }
            for name, arguments in signatures.items():
                function = getattr(self._library, name)
                function.argtypes, function.restype = arguments, ctypes.c_int
            error_string = getattr(self._library, 'nvmlErrorString', None)
            if error_string is not None:
                error_string.argtypes, error_string.restype = [ctypes.c_int], ctypes.c_char_p
            self._call('nvmlInit_v2')
            self._initialized = True
        except Exception as exc:
            self._initialization_error = f'NVML telemetry unavailable: {exc}'

    def _device(self, index):
        result = {'index': index, 'name': None, 'utilization_percent': None,
                  'memory_used_mb': None, 'memory_total_mb': None, 'telemetry_error': None}
        handle = ctypes.c_void_p()
        try:
            self._call('nvmlDeviceGetHandleByIndex_v2', index, ctypes.byref(handle))
            if not handle.value:
                raise RuntimeError('NVML returned an empty device handle')
        except Exception as exc:
            result['telemetry_error'] = str(exc)
            return result
        errors = []
        try:
            name = ctypes.create_string_buffer(256)
            self._call('nvmlDeviceGetName', handle, name, len(name))
            result['name'] = name.value.decode('utf-8', errors='replace') or None
            if result['name'] is None:
                raise RuntimeError('NVML returned an unavailable device name')
        except Exception as exc:
            errors.append(str(exc))
        try:
            utilization = _Utilization()
            self._call('nvmlDeviceGetUtilizationRates', handle, ctypes.byref(utilization))
            if not 0 <= utilization.gpu <= 100:
                raise RuntimeError('NVML returned an unavailable/invalid GPU utilization value')
            result['utilization_percent'] = utilization.gpu
        except Exception as exc:
            errors.append(str(exc))
        try:
            memory = _Memory()
            self._call('nvmlDeviceGetMemoryInfo', handle, ctypes.byref(memory))
            if not memory.total or memory.used > memory.total or memory.free > memory.total:
                raise RuntimeError('NVML returned unavailable/invalid device memory values')
            result['memory_used_mb'] = round(memory.used / MIB, 2)
            result['memory_total_mb'] = round(memory.total / MIB, 2)
        except Exception as exc:
            errors.append(str(exc))
        result['telemetry_error'] = '; '.join(errors) or None
        return result

    def read(self):
        with self._lock:
            result = {'available': False, 'source': 'nvml',
                'scope': 'total_device_all_processes', 'sampled_at': time.time(),
                'gpus': [], 'telemetry_error': None, 'torch': loaded_torch_memory()}
            if self._closed:
                result['telemetry_error'] = self._close_error or 'GPU telemetry reader is closed'
                return result
            self._initialize()
            if not self._initialized:
                result['telemetry_error'] = self._initialization_error
                return result
            try:
                count = ctypes.c_uint()
                self._call('nvmlDeviceGetCount_v2', ctypes.byref(count))
                if count.value > 1024:
                    raise RuntimeError('NVML returned an invalid device count')
                result['gpus'] = [self._device(index) for index in range(count.value)]
                result['available'] = True
                errors = [f'GPU {gpu["index"]}: {gpu["telemetry_error"]}'
                          for gpu in result['gpus'] if gpu['telemetry_error']]
                result['telemetry_error'] = '; '.join(errors) or None
            except Exception as exc:
                result['telemetry_error'] = f'NVML telemetry read failed: {exc}'
            return result

    def close(self):
        """Idempotent cleanup. Return a shutdown error instead of masking inference."""
        with self._lock:
            if self._closed:
                return self._close_error
            self._closed = True
            if self._initialized:
                self._initialized = False
                try:
                    self._call('nvmlShutdown')
                except Exception as exc:
                    self._close_error = f'NVML telemetry shutdown failed: {exc}'
            return self._close_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exception, traceback):
        self.close()
        return False

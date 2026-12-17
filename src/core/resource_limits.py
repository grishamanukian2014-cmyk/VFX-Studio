"""Resource policy for one native inference worker, without model dependencies.

Windows CPU throttling uses a Job Object (worker plus children). RAM means the
worker's *resident working set*, not committed virtual memory or VRAM. A hard
working-set maximum allows Windows to page memory to disk; it does not make a
large model fit in the system commit limit. No process is killed by closing our
Job Object. Unsupported requested OS limits fail explicitly.

Primary API references:
https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information
https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-setprocessworkingsetsizeex
"""
from collections.abc import Mapping
import ctypes
from dataclasses import asdict, dataclass
import math
import os
import sys
import time

GIB = 1024 ** 3
MIB = 1024 ** 2
DWORD = ctypes.c_uint32
BOOL = ctypes.c_int32
HANDLE = ctypes.c_void_p
SIZE_T = ctypes.c_size_t


def logical_cpu_count():
    """Logical CPUs available to this process; never impose a smaller affinity."""
    process_count = getattr(os, 'process_cpu_count', os.cpu_count)()
    return max(1, process_count or os.cpu_count() or 1)


@dataclass(frozen=True)
class ResourceSettings:
    ram_limit_gb: float = 0
    cpu_percent: int = 100
    cpu_threads: int = 0
    turbo_enabled: bool = False
    turbo_reserve_gb: float = 2
    turbo_cpu_target: int = 95

    def __post_init__(self):
        if isinstance(self.ram_limit_gb, bool) or not isinstance(self.ram_limit_gb, (int, float)):
            raise ValueError('RAM limit must be a number of GiB')
        if not 0 <= self.ram_limit_gb <= 65536 or not math.isfinite(self.ram_limit_gb):
            raise ValueError('RAM limit must be between 0 and 65536 GiB')
        if 0 < self.ram_limit_gb < 1 / 8:
            raise ValueError('RAM limit must be 0 (automatic) or at least 128 MiB')
        for key, low, high in (('cpu_percent', 1, 100), ('cpu_threads', 0, logical_cpu_count())):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f'{key} must be an integer between {low} and {high}')
        if type(self.turbo_enabled) is not bool:
            raise ValueError('turbo_enabled must be a boolean')
        if (isinstance(self.turbo_reserve_gb, bool) or
                not isinstance(self.turbo_reserve_gb, (int, float)) or
                not .5 <= self.turbo_reserve_gb <= 65536 or not math.isfinite(self.turbo_reserve_gb)):
            raise ValueError('Turbo memory reserve must be between 0.5 and 65536 GiB')
        if type(self.turbo_cpu_target) is not int or not 10 <= self.turbo_cpu_target <= 99:
            raise ValueError('Turbo total CPU target must be an integer between 10 and 99')

    @property
    def effective_threads(self):
        return logical_cpu_count() if self.turbo_enabled else self.cpu_threads or logical_cpu_count()

    def as_dict(self):
        return asdict(self)


def normalize_resource_settings(value=None):
    if value is None:
        return ResourceSettings()
    if isinstance(value, ResourceSettings):
        # Revalidate the thread count after migration to another machine.
        return ResourceSettings(**value.as_dict())
    if not isinstance(value, Mapping):
        raise ValueError('Resource settings must be an object')
    unknown = set(value) - set(ResourceSettings.__dataclass_fields__)
    if unknown:
        raise ValueError('Unknown resource settings: ' + ', '.join(sorted(map(str, unknown))))
    return ResourceSettings(**value)


def resource_environment(settings=None):
    settings = normalize_resource_settings(settings)
    count = str(settings.effective_threads)
    return {key: count for key in (
        'VFX_CPU_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
        'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')}


def configure_native_threads(settings=None):
    """Worker-only OpenCV pool setup. PyTorch is configured by its own adapter."""
    settings = normalize_resource_settings(settings)
    import cv2
    cv2.setNumThreads(settings.effective_threads)
    return {'opencv_threads': cv2.getNumThreads()}


class _MemoryStatus(ctypes.Structure):
    _fields_ = [('length', DWORD), ('load', DWORD)] + [
        (name, ctypes.c_uint64) for name in ('total_physical', 'available_physical',
        'total_pagefile', 'available_pagefile', 'total_virtual', 'available_virtual',
        'available_extended_virtual')]


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [('size', DWORD)] + [(name, SIZE_T) for name in (
        'commit_total', 'commit_limit', 'commit_peak', 'physical_total', 'physical_available',
        'system_cache', 'kernel_total', 'kernel_paged', 'kernel_nonpaged', 'page_size')]
    _fields_ += [(name, DWORD) for name in ('handle_count', 'process_count', 'thread_count')]


class _CpuRate(ctypes.Structure):
    # The native anonymous union is one DWORD in hard-cap mode.
    _fields_ = [('flags', DWORD), ('rate', DWORD)]


class _MemoryCounters(ctypes.Structure):
    _fields_ = [('size', DWORD), ('page_faults', DWORD)] + [
        (name, SIZE_T) for name in ('peak_resident', 'resident', 'peak_paged_pool',
        'paged_pool', 'peak_nonpaged_pool', 'nonpaged_pool', 'commit', 'peak_commit',
        'private_commit')]


class _FileTime(ctypes.Structure):
    _fields_ = [('low', DWORD), ('high', DWORD)]

    def seconds(self):
        return ((self.high << 32) | self.low) / 10_000_000


class _JobAccounting(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in (
        'total_user_time', 'total_kernel_time', 'period_user_time', 'period_kernel_time')]
    _fields_ += [(name, DWORD) for name in (
        'page_faults', 'total_processes', 'active_processes', 'terminated_processes')]


def _windows_api():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'GetCurrentProcess': ([], HANDLE),
        'GlobalMemoryStatusEx': ([ctypes.POINTER(_MemoryStatus)], BOOL),
        'CreateJobObjectW': ([ctypes.c_void_p, ctypes.c_wchar_p], HANDLE),
        'SetInformationJobObject': ([HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD], BOOL),
        'QueryInformationJobObject': ([HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD, ctypes.c_void_p], BOOL),
        'AssignProcessToJobObject': ([HANDLE, HANDLE], BOOL),
        'CloseHandle': ([HANDLE], BOOL),
        'GetProcessWorkingSetSizeEx': ([HANDLE, ctypes.POINTER(SIZE_T), ctypes.POINTER(SIZE_T), ctypes.POINTER(DWORD)], BOOL),
        'SetProcessWorkingSetSizeEx': ([HANDLE, SIZE_T, SIZE_T, DWORD], BOOL),
        'K32GetProcessMemoryInfo': ([HANDLE, ctypes.POINTER(_MemoryCounters), DWORD], BOOL),
        'GetProcessTimes': ([HANDLE] + [ctypes.POINTER(_FileTime)] * 4, BOOL),
        'GetSystemTimes': ([ctypes.POINTER(_FileTime)] * 3, BOOL),
        'K32GetPerformanceInfo': ([ctypes.POINTER(_PerformanceInfo), DWORD], BOOL),
        'GetActiveProcessorCount': ([ctypes.c_uint16], DWORD),
        'GetPriorityClass': ([HANDLE], DWORD),
        'SetPriorityClass': ([HANDLE, DWORD], BOOL),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(kernel, name)
        function.argtypes, function.restype = arguments, result
    return kernel


def _check(value, operation):
    if not value:
        error = ctypes.get_last_error()
        raise RuntimeError(f'{operation} failed (Windows error {error}: {ctypes.FormatError(error).strip()})')
    return value


def system_resources():
    """Hardware inventory; support flags are capabilities, not successful application."""
    total = available = commit_available = commit_limit = None
    turbo_supported = False
    windows = os.name == 'nt'
    if windows:
        api = _windows_api()
        memory = _MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        _check(api.GlobalMemoryStatusEx(ctypes.byref(memory)), 'Read system RAM')
        total, available = memory.total_physical / GIB, memory.available_physical / GIB
        version = sys.getwindowsversion()
        cpu_supported = (version.major, version.minor) >= (6, 2)
        ram_supported = (version.major, version.minor) >= (6, 0)
        performance = _PerformanceInfo()
        performance.size = ctypes.sizeof(performance)
        _check(api.K32GetPerformanceInfo(ctypes.byref(performance), performance.size), 'Read system commit')
        commit_limit = performance.commit_limit * performance.page_size
        commit_available = max(0, performance.commit_limit - performance.commit_total) * performance.page_size
        # GetSystemTimes does not aggregate every processor group above 64 CPUs.
        turbo_supported = bool(cpu_supported and ram_supported and api.GetActiveProcessorCount(0xffff) <= 64)
    else:
        cpu_supported = ram_supported = False
        try:
            total = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / GIB
            available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / GIB
        except (AttributeError, OSError, ValueError):
            pass
    return {'logical_cpus': logical_cpu_count(),
            'total_ram_bytes': round(total * GIB) if total is not None else None,
            'available_ram_bytes': round(available * GIB) if available is not None else None,
            'total_ram_gb': total,
            'available_ram_gb': available, 'cpu_limit_supported': cpu_supported,
            'ram_limit_supported': ram_supported, 'platform': sys.platform,
            'available_commit_bytes': commit_available, 'commit_limit_bytes': commit_limit,
            'available_commit_gb': commit_available / GIB if commit_available is not None else None,
            'turbo_supported': turbo_supported,
            'ram_limit_scope': 'inference_worker_resident_working_set',
            'cpu_limit_scope': 'inference_worker_and_children',
            'defaults': ResourceSettings().as_dict()}


class ResourceLimiter:
    """Apply before heavy imports. Use in the isolated worker, never the Studio UI.

    The percentage is a ceiling over all machine CPUs, not an instruction to
    keep them busy. Serial operators and I/O can still use fewer threads. Job
    hierarchy restrictions imposed by the host may reduce the effective quota.
    The context restores our working-set policy and environment on exit.
    """
    def __init__(self, settings=None):
        self.settings = normalize_resource_settings(settings)
        self._api = self._process = self._job = self._old_working_set = None
        self._old_environment = None
        self._sample = None
        self._entered = False
        self._old_priority = None
        self._cpu_ceiling = self.settings.cpu_percent
        self._resident_ceiling = None
        self._system_sample = None
        self._monitor_thread = None

    def __enter__(self):
        if self._entered:
            raise RuntimeError('ResourceLimiter cannot be entered twice')
        self._entered = True
        environment = resource_environment(self.settings)
        self._old_environment = {key: os.environ.get(key) for key in environment}
        os.environ.update(environment)
        try:
            if os.name != 'nt':
                if self.settings.cpu_percent < 100 or self.settings.ram_limit_gb or self.settings.turbo_enabled:
                    raise RuntimeError('CPU percentage and resident RAM limits require Windows; thread limits remain portable')
                return self
            self._api = _windows_api()
            self._process = self._api.GetCurrentProcess()
            if self.settings.turbo_enabled:
                system = system_resources()
                if not system['turbo_supported']:
                    raise RuntimeError('Turbo requires Windows CPU control and at most 64 logical processors')
                if self.settings.turbo_reserve_gb >= system['total_ram_gb'] - .125:
                    raise ValueError('Turbo memory reserve must leave at least 128 MiB for the worker')
                self._cpu_ceiling = min(self.settings.cpu_percent, self.settings.turbo_cpu_target)
            if self.settings.cpu_percent < 100 or self.settings.turbo_enabled:
                self._job = _check(self._api.CreateJobObjectW(None, None), 'Create inference CPU job')
                rate = _CpuRate(0x1 | 0x4, self._cpu_ceiling * 100)
                _check(self._api.SetInformationJobObject(self._job, 15, ctypes.byref(rate), ctypes.sizeof(rate)),
                       'Apply inference CPU ceiling')
                _check(self._api.AssignProcessToJobObject(self._job, self._process), 'Assign inference worker to CPU job')
            if self.settings.ram_limit_gb or self.settings.turbo_enabled:
                minimum, maximum, flags = SIZE_T(), SIZE_T(), DWORD()
                _check(self._api.GetProcessWorkingSetSizeEx(self._process, ctypes.byref(minimum),
                    ctypes.byref(maximum), ctypes.byref(flags)), 'Read worker working-set limits')
                old = (minimum.value, maximum.value, flags.value)
                self._old_working_set = old
                budget = self.settings.ram_limit_gb
                if self.settings.turbo_enabled:
                    budget = min(budget or system['total_ram_gb'],
                                 system['total_ram_gb'] - self.settings.turbo_reserve_gb)
                self.set_resident_ceiling(int(budget * GIB))
            if self.settings.turbo_enabled:
                self._old_priority = _check(self._api.GetPriorityClass(self._process), 'Read inference priority')
                _check(self._api.SetPriorityClass(self._process, 0x4000), 'Set inference priority below normal')
            return self
        except BaseException as error:
            try:
                self.close()
            except RuntimeError as cleanup_error:
                error.add_note(str(cleanup_error))
            raise

    def policy(self):
        return {**self.settings.as_dict(), 'effective_cpu_threads': self.settings.effective_threads,
                'cpu_limit_applied': bool(self._job),
                'ram_limit_applied': self._old_working_set is not None,
                'current_cpu_ceiling_percent': self._cpu_ceiling,
                'current_resident_ceiling_gb': self._resident_ceiling / GIB if self._resident_ceiling else None,
                'priority_below_normal': self._old_priority is not None,
                'cpu_limit_scope': 'inference_worker_and_children',
                'ram_limit_scope': 'inference_worker_resident_working_set'}

    def set_cpu_ceiling(self, percent):
        """Update only our Job Object quota; never mutate a running native thread pool."""
        if type(percent) is not int or not 1 <= percent <= self.settings.cpu_percent:
            raise ValueError('Dynamic CPU quota is outside the configured ceiling')
        if not self._job:
            raise RuntimeError('Dynamic CPU quota requires an active CPU job')
        rate = _CpuRate(0x1 | 0x4, percent * 100)
        _check(self._api.SetInformationJobObject(self._job, 15, ctypes.byref(rate), ctypes.sizeof(rate)),
               'Update inference CPU ceiling')
        self._cpu_ceiling = percent

    def set_resident_ceiling(self, byte_count):
        if self._old_working_set is None or byte_count < 128 * MIB:
            raise ValueError('Dynamic resident ceiling requires an active working-set policy and at least 128 MiB')
        _check(self._api.SetProcessWorkingSetSizeEx(self._process, MIB, int(byte_count), 0x2 | 0x4),
               'Apply resident RAM ceiling')
        self._resident_ceiling = int(byte_count)

    def system_snapshot(self):
        if self._api is None:
            raise RuntimeError('Live system telemetry requires Windows')
        idle, kernel, user = (_FileTime() for _ in range(3))
        _check(self._api.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)),
               'Read total system CPU time')
        total, idle_seconds = kernel.seconds() + user.seconds(), idle.seconds()
        cpu = None
        if self._system_sample is not None:
            old_total, old_idle = self._system_sample
            elapsed = total - old_total
            if elapsed > 0:
                cpu = max(0, min(100, (elapsed - (idle_seconds - old_idle)) / elapsed * 100))
        self._system_sample = total, idle_seconds
        performance = _PerformanceInfo()
        performance.size = ctypes.sizeof(performance)
        _check(self._api.K32GetPerformanceInfo(ctypes.byref(performance), performance.size), 'Read system memory pressure')
        return {'system_cpu_percent': round(cpu, 2) if cpu is not None else None,
                'available_ram_gb': performance.physical_available * performance.page_size / GIB,
                'total_ram_gb': performance.physical_total * performance.page_size / GIB,
                'available_commit_gb': max(0, performance.commit_limit - performance.commit_total) * performance.page_size / GIB,
                'commit_limit_gb': performance.commit_limit * performance.page_size / GIB}

    def snapshot(self):
        if self._api is None:
            return {'resident_ram_mb': None, 'peak_resident_ram_mb': None,
                    'private_commit_mb': None, 'cpu_percent': None, 'cpu_scope': 'inference_worker'}
        counters = _MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        _check(self._api.K32GetProcessMemoryInfo(self._process, ctypes.byref(counters), counters.size),
               'Read inference worker memory')
        if self._job:
            times = _JobAccounting()
            _check(self._api.QueryInformationJobObject(self._job, 1, ctypes.byref(times), ctypes.sizeof(times), None),
                   'Read inference CPU accounting')
            cpu_seconds = (times.total_user_time + times.total_kernel_time) / 10_000_000
            scope = 'inference_worker_and_children'
        else:
            creation, exit_time, kernel, user = (_FileTime() for _ in range(4))
            _check(self._api.GetProcessTimes(self._process, ctypes.byref(creation), ctypes.byref(exit_time),
                   ctypes.byref(kernel), ctypes.byref(user)), 'Read inference worker CPU time')
            cpu_seconds = kernel.seconds() + user.seconds()
            scope = 'inference_worker'
        wall = time.monotonic()
        cpu_percent = None
        if self._sample is not None:
            old_wall, old_cpu = self._sample
            interval = wall - old_wall
            if interval > 0:
                cpu_percent = max(0, min(100, (cpu_seconds - old_cpu) / interval / (os.cpu_count() or 1) * 100))
        self._sample = (wall, cpu_seconds)
        return {'resident_ram_mb': round(counters.resident / MIB, 2),
                'peak_resident_ram_mb': round(counters.peak_resident / MIB, 2),
                'private_commit_mb': round(counters.private_commit / MIB, 2),
                'cpu_percent': round(cpu_percent, 2) if cpu_percent is not None else None,
                'cpu_scope': scope}

    def close(self):
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            # The isolated worker is exiting with an explicit failure. Keep
            # handles valid until process exit instead of racing a late tick.
            raise RuntimeError('Adaptive CPU monitor is still active; resource limits retained until worker exits')
        errors = []
        try:
            if self._old_priority is not None:
                previous, self._old_priority = self._old_priority, None
                try:
                    _check(self._api.SetPriorityClass(self._process, previous), 'Restore inference priority')
                except RuntimeError as error:
                    errors.append(str(error))
            if self._old_working_set is not None:
                old, self._old_working_set = self._old_working_set, None
                try:
                    _check(self._api.SetProcessWorkingSetSizeEx(self._process, *old), 'Restore worker working-set limits')
                except RuntimeError as error:
                    errors.append(str(error))
            if self._job:
                job, self._job = self._job, None
                try:
                    # Disabling policy before close is necessary if this context
                    # ends while its worker remains alive. No kill-on-close flag.
                    disabled = _CpuRate(0, 0)
                    _check(self._api.SetInformationJobObject(job, 15, ctypes.byref(disabled), ctypes.sizeof(disabled)),
                           'Disable inference CPU ceiling')
                except RuntimeError as error:
                    errors.append(str(error))
                finally:
                    try:
                        _check(self._api.CloseHandle(job), 'Close inference CPU job')
                    except RuntimeError as error:
                        errors.append(str(error))
        finally:
            if self._old_environment is not None:
                for key, old in self._old_environment.items():
                    if old is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old
                self._old_environment = None
        if errors:
            raise RuntimeError('; '.join(errors))

    def __exit__(self, exc_type, exception, traceback):
        try:
            self.close()
        except RuntimeError as error:
            if exception is None:
                raise
            exception.add_note(str(error))
        return False

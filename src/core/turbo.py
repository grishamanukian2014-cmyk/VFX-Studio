"""Adaptive worker policy. No model internals, artificial busy work or thread suspension.

Only Windows scheduling quota and resident working-set limits change while native
operators run. Numerical pools stay on all available CPUs for the entire attempt.
System CPU includes other applications; commit is sampled separately from RAM.
"""
from dataclasses import dataclass
import math
import threading
import time

from .resource_limits import GIB, MIB, normalize_resource_settings


@dataclass(frozen=True)
class TurboDecision:
    cpu_ceiling_percent: int
    resident_ceiling_bytes: int
    state: str
    reason: str
    critical: bool


class TurboController:
    """Bounded feedback controller, deliberately independent of telemetry/Win32."""
    def __init__(self, settings):
        self.settings = normalize_resource_settings(settings)
        self.maximum = min(self.settings.cpu_percent, self.settings.turbo_cpu_target)
        self.ceiling = self.maximum
        self.critical = False

    def update(self, system, usage):
        reserve = self.settings.turbo_reserve_gb
        required = ('available_ram_gb', 'available_commit_gb', 'total_ram_gb')
        if any(not isinstance(system.get(k), (float, int)) or
               not math.isfinite(system[k]) or system[k] < 0 for k in required):
            raise RuntimeError('Turbo memory telemetry is missing or invalid')
        ram, commit = system['available_ram_gb'], system['available_commit_gb']
        critical_ram, critical_commit = max(.25, reserve * .25), max(.5, reserve * .25)
        if self.critical:
            self.critical = ram < critical_ram * 1.5 or commit < critical_commit * 1.5
        else:
            self.critical = ram < critical_ram or commit < critical_commit
        pressure = ram < reserve or commit < reserve
        target = self.settings.turbo_cpu_target
        total, worker = system.get('system_cpu_percent'), usage.get('cpu_percent')
        desired = self.maximum
        if total is not None:
            if not isinstance(total, (int, float)) or not math.isfinite(total) or not 0 <= total <= 100:
                raise RuntimeError('Turbo CPU telemetry is invalid')
            # The first interval may not yet have a worker CPU delta. Do not
            # assume every busy CPU belongs to us while calibrating.
            worker = worker if isinstance(worker, (int, float)) and math.isfinite(worker) else 0
            other = max(0, total - worker)
            desired = min(desired, max(1, math.floor(target - other)))
            if total > target + 1:
                desired = min(desired, max(1, self.ceiling - math.ceil(total - target)))
        if self.critical:
            desired, state, reason = 1, 'memory_pressure', 'critical_memory'
        elif pressure:
            desired, state, reason = min(desired, 25), 'memory_pressure', 'memory_reserve'
        elif desired < self.maximum:
            state, reason = 'headroom', 'cpu_headroom'
        else:
            state, reason = 'running', 'target'
        # Immediate reductions protect interactive work; gentle recovery avoids
        # rapidly alternating high/low quotas after another process finishes.
        self.ceiling = desired if desired <= self.ceiling else min(desired, self.ceiling + 3)
        resident = usage.get('resident_ram_mb')
        if not isinstance(resident, (int, float)) or not math.isfinite(resident) or resident < 0:
            raise RuntimeError('Turbo worker memory telemetry is missing or invalid')
        budget = max(.125, resident / 1024 + ram - reserve)
        budget = min(budget, max(.125, system['total_ram_gb'] - reserve))
        if self.settings.ram_limit_gb:
            budget = min(budget, self.settings.ram_limit_gb)
        return TurboDecision(self.ceiling, int(budget * GIB), state, reason, self.critical)


class TurboGovernor:
    """One telemetry thread per worker; only the inference thread enters boundaries.

    A critical-memory wait happens after a checkpoint/step or before heavy imports.
    A timeout raises a normal recoverable job error, never terminates Windows or
    unrelated processes. An in-flight native allocation cannot be preempted safely.
    """
    def __init__(self, limiter, emit, *, interval=1.0, wait_timeout=120.0):
        self.limiter, self.emit = limiter, emit
        self.settings = limiter.settings
        self.controller = TurboController(self.settings)
        self.interval, self.wait_timeout = interval, wait_timeout
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._thread = None
        self._latest = None
        self._error = None
        self._waiting = False
        self._last_sample = None
        self._gpu_reader = None
        self._gpu_thread = None
        self._gpu_sample = None
        self._gpu_sample_time = None

    def _tick(self):
        system, usage = self.limiter.system_snapshot(), self.limiter.snapshot()
        decision = self.controller.update(system, usage)
        if decision.cpu_ceiling_percent != self.limiter.policy()['current_cpu_ceiling_percent']:
            self.limiter.set_cpu_ceiling(decision.cpu_ceiling_percent)
        old_budget = self.limiter.policy()['current_resident_ceiling_gb']
        old_bytes = int(old_budget * GIB) if old_budget else decision.resident_ceiling_bytes
        new_bytes = decision.resident_ceiling_bytes
        # Avoid trimming caches for tiny fluctuations. Growth is gradual;
        # pressure-driven reductions take effect immediately.
        if abs(new_bytes - old_bytes) >= 128 * MIB:
            self.limiter.set_resident_ceiling(min(new_bytes, old_bytes + 256 * MIB))
        with self._lock:
            gpu = self._gpu_sample or {}
            if self._gpu_sample_time is not None and time.monotonic() - self._gpu_sample_time > 15:
                gpu = {**gpu, 'gpus': [], 'torch': None,
                       'telemetry_error': 'GPU telemetry is stale; waiting for driver sample'}
            self._last_sample = time.monotonic()
            self._latest = {
                **system, 'state': 'waiting' if self._waiting else decision.state,
                'reason': decision.reason, 'critical': decision.critical,
                'cpu_ceiling_percent': decision.cpu_ceiling_percent,
                'cpu_target_percent': self.settings.turbo_cpu_target,
                'reserve_gb': self.settings.turbo_reserve_gb,
                'worker_cpu_percent': usage.get('cpu_percent'),
                'resident_ceiling_gb': self.limiter.policy()['current_resident_ceiling_gb'],
                'sampled_at': time.time(), 'monitor_interval_seconds': self.interval,
                'gpus': gpu.get('gpus', []), 'gpu_scope': gpu.get('scope'),
                'gpu_sampled_at': gpu.get('sampled_at'),
                'gpu_telemetry_error': gpu.get('telemetry_error'),
                'torch_memory': gpu.get('torch'),
            }
            turbo = dict(self._latest)
        self.emit({'type': 'resources', 'effective': self.limiter.policy(), 'usage': usage, 'turbo': turbo})

    def _monitor_gpu(self):
        # A driver query must never block CPU/commit feedback or checkpoint
        # waits. This optional thread owns its NVML context and closes it itself.
        try:
            while not self._stop.is_set():
                sample = self._gpu_reader.read()
                with self._lock:
                    self._gpu_sample = sample
                    self._gpu_sample_time = time.monotonic()
                if self._stop.wait(5): break
        except Exception as exc:
            with self._lock:
                self._gpu_sample = {'gpus': [], 'telemetry_error': str(exc), 'sampled_at': time.time()}
        finally:
            shutdown_error = self._gpu_reader.close()
            if shutdown_error:
                with self._lock:
                    if self._gpu_sample is not None:
                        self._gpu_sample['shutdown_error'] = shutdown_error

    def _monitor(self):
        try:
            while not self._stop.wait(self.interval):
                self._tick()
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                turbo = dict(self._latest or {}, state='error', reason='monitor_error', error=str(exc))
            # Fail conservatively until the next cooperative boundary can raise.
            try:
                self.limiter.set_cpu_ceiling(1)
                turbo['cpu_ceiling_percent'] = 1
            except Exception as throttle_error:
                turbo['throttle_error'] = str(throttle_error)
            self.emit({'type': 'resources', 'effective': self.limiter.policy(), 'turbo': turbo})

    def __enter__(self):
        if not self.settings.turbo_enabled:
            return self
        from .gpu_telemetry import GpuTelemetryReader
        self._gpu_reader = GpuTelemetryReader()
        try:
            self._tick()
        except BaseException:
            self._gpu_reader.close()
            raise
        self._gpu_thread = threading.Thread(target=self._monitor_gpu, name='vfx-gpu-monitor', daemon=True)
        self._gpu_thread.start()
        self._thread = threading.Thread(target=self._monitor, name='vfx-turbo-monitor', daemon=True)
        self.limiter._monitor_thread = self._thread
        self._thread.start()
        return self

    def boundary(self):
        if not self.settings.turbo_enabled:
            return
        started = time.monotonic()
        while True:
            with self._lock:
                if self._error:
                    raise RuntimeError('Турбо: монитор ресурсов остановлен: ' + self._error)
                if self._last_sample is None or time.monotonic() - self._last_sample > max(5, self.interval * 5):
                    raise RuntimeError('Турбо: устарели измерения ресурсов. Задачу можно продолжить из истории.')
                if not self._latest['critical']:
                    self._waiting = False
                    return
                self._waiting = True
            if time.monotonic() - started >= self.wait_timeout:
                raise RuntimeError('Турбо: критически мало свободной RAM или системного commit. '
                                   'Ожидание памяти завершено; освободите память и продолжите задачу из истории.')
            # Cooperative wait releases Python's GIL; OS control and telemetry
            # continue, and the parent may cancel the isolated worker normally.
            self._stop.wait(min(.25, self.interval))

    def __exit__(self, exc_type, exception, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5, self.interval * 3))
            if self._thread.is_alive():
                raise RuntimeError('Turbo monitor did not stop; refusing to restore live limits')
            with self._lock:
                turbo = dict(self._latest or {}, state='stopped', reason='stopped', critical=False)
            self._gpu_thread.join(timeout=1)
            with self._lock:
                gpu = dict(self._gpu_sample or {})
            # Torch reads no driver telemetry and does not initialize CUDA.
            from .gpu_telemetry import loaded_torch_memory
            turbo.update(gpus=gpu.get('gpus', []), gpu_scope=gpu.get('scope'),
                         gpu_sampled_at=gpu.get('sampled_at'),
                         gpu_telemetry_error=gpu.get('telemetry_error'), torch_memory=loaded_torch_memory())
            if self._gpu_thread.is_alive():
                # The optional reader never accesses limiter handles. Its
                # daemon can finish later; inference limits may safely restore.
                turbo['gpu_telemetry_error'] = 'GPU driver telemetry read is still pending; optional monitor did not stop'
            if gpu.get('shutdown_error'): turbo['gpu_shutdown_error'] = gpu['shutdown_error']
            self.emit({'type': 'resources', 'effective': self.limiter.policy(),
                       'usage': self.limiter.snapshot(), 'turbo': turbo})
        return False

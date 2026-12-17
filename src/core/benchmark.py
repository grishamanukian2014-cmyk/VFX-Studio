"""Honest backend-neutral benchmark records; importing this module never loads ML.

Stage timings are wall-clock intervals and may overlap. GPU utilization is a
sampled whole-device value, not a per-worker measurement. Missing metrics stay
None. A speed comparison is valid only for the same explicit workload identity.
"""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import threading
import time
from uuid import uuid4


def _number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


class BenchmarkRecorder:
    def __init__(self, workload=None, *, clock=time.perf_counter):
        self.workload = json.loads(json.dumps(workload, allow_nan=False))
        self._clock = clock
        self._started = clock()
        self._finished = None
        self._status = 'running'
        self._stages = defaultdict(lambda: {'calls': 0, 'wall_seconds': 0.0, 'failures': 0})
        self._counters = defaultdict(lambda: {'count': 0, 'bytes': 0})
        self._peaks = {}
        self._metadata = {}
        self._samples = defaultdict(lambda: {'count': 0, 'sum': 0.0, 'min': None, 'max': None})
        self._lock = threading.RLock()

    @contextmanager
    def span(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError('Stage must have a nonempty name')
        started = self._clock()
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            with self._lock:
                item = self._stages[name]
                item['calls'] += 1
                item['wall_seconds'] += max(0.0, self._clock() - started)
                item['failures'] += int(failed)

    def counter(self, name, *, count=1, nbytes=0):
        if not isinstance(name, str) or not name:
            raise ValueError('Counter must have a nonempty name')
        if type(count) is not int or count < 0 or type(nbytes) is not int or nbytes < 0:
            raise ValueError('Counter count and bytes must be nonnegative integers')
        with self._lock:
            item = self._counters[name]
            item['count'] += count
            item['bytes'] += nbytes

    def annotate(self, name, value):
        """Attach finite JSON metadata (plan/cache counters), copying mutable input."""
        if not isinstance(name, str) or not name:
            raise ValueError('Metadata must have a nonempty name')
        try:
            copied = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError('Benchmark metadata must be finite JSON data') from exc
        with self._lock:
            self._metadata[name] = copied
        return self

    def observe_event(self, event):
        """Consume real worker resources/turbo samples; ignore absent/invalid data."""
        if not isinstance(event, dict):
            return
        usage = event.get('usage') or {}
        turbo = event.get('turbo') or {}
        # Turbo also emits system information at top level in its own events.
        gpus = turbo.get('gpus') or event.get('gpus') or []
        torch_memory = turbo.get('torch_memory') or event.get('torch_memory') or {}
        with self._lock:
            for key in ('resident_ram_mb', 'peak_resident_ram_mb', 'private_commit_mb'):
                value = usage.get(key)
                if _number(value) and value >= 0:
                    self._peaks[key] = max(self._peaks.get(key, 0), value)
            self._sample('worker_cpu_percent', usage.get('cpu_percent'))
            for gpu in gpus:
                if not isinstance(gpu, dict):
                    continue
                index = gpu.get('index')
                self._sample(f'gpu_{index}_utilization_percent', gpu.get('utilization_percent'))
                used = gpu.get('memory_used_mb')
                if _number(used) and used >= 0:
                    key = f'gpu_{index}_device_memory_used_mb'
                    self._peaks[key] = max(self._peaks.get(key, 0), used)
            for device in torch_memory.get('devices') or []:
                index = device.get('cuda_index')
                for key in ('memory_peak_allocated_mb', 'memory_peak_reserved_mb'):
                    value = device.get(key)
                    if _number(value) and value >= 0:
                        label = f'cuda_{index}_{key}'
                        self._peaks[label] = max(self._peaks.get(label, 0), value)

    def _sample(self, name, value):
        if not _number(value) or not 0 <= value <= 100:
            return
        item = self._samples[name]
        item['count'] += 1
        item['sum'] += value
        item['min'] = value if item['min'] is None else min(item['min'], value)
        item['max'] = value if item['max'] is None else max(item['max'], value)

    def finish(self, status='completed'):
        if status not in ('completed', 'failed', 'cancelled'):
            raise ValueError('Invalid benchmark status')
        with self._lock:
            if self._finished is None:
                self._finished = self._clock()
                self._status = status
        return self.report()

    def report(self):
        with self._lock:
            return {
                'format': 'vfx-benchmark', 'version': 1, 'status': self._status,
                'workload': json.loads(json.dumps(self.workload)),
                'wall_seconds': max(0.0, (self._finished if self._finished is not None else self._clock()) - self._started),
                'stages': {name: dict(value) for name, value in self._stages.items()},
                'counters': {name: dict(value) for name, value in self._counters.items()},
                'resource_peaks': dict(self._peaks),
                'metadata': json.loads(json.dumps(self._metadata)),
                'resource_samples': {name: {
                    'count': value['count'], 'arithmetic_mean': value['sum'] / value['count'],
                    'min': value['min'], 'max': value['max'],
                } for name, value in self._samples.items()},
                'timing_scope': 'wall intervals; nested/concurrent stages overlap and must not be summed',
                'utilization_scope': 'GPU utilization is sampled whole-device/all-processes; means are not time weighted',
                'quality': None,
            }


def write_benchmark(path, report):
    """Atomic JSON, with no tensor or executable-object deserialization."""
    path = Path(path)
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid4().hex + '.tmp')
    try:
        temporary.write_text(data + '\n', encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def compare_benchmarks(before, after):
    """Compare only identical explicit workloads, never manufacture a quality claim."""
    if before.get('workload') is None or before.get('workload') != after.get('workload'):
        raise ValueError('Benchmarks must describe the same non-null workload')
    if before.get('status') != 'completed' or after.get('status') != 'completed':
        raise ValueError('Only completed benchmarks can be compared')
    old, new = before.get('wall_seconds'), after.get('wall_seconds')
    if not _number(old) or not _number(new) or old <= 0 or new <= 0:
        raise ValueError('Completed benchmark durations must be finite and positive')
    shared = set(before.get('resource_peaks', {})) & set(after.get('resource_peaks', {}))
    return {
        'workload': before['workload'], 'before_seconds': old, 'after_seconds': new,
        'speed_ratio': old / new, 'wall_change_percent': 100 * (new - old) / old,
        'resource_peak_changes': {key: after['resource_peaks'][key] - before['resource_peaks'][key] for key in sorted(shared)},
        'quality': None,
    }


def compare_rgb_frames(before, after):
    """Exact raw RGB comparison; this measures numerical drift, not visual quality.

    Frames are byte buffers with the same dimensions. Container/codec bytes are
    unsuitable because lossy re-encoding can change otherwise identical pixels.
    """
    from itertools import zip_longest
    missing = object()
    old_hash, new_hash = sha256(), sha256()
    total, squared_error, max_absolute, count = 0, 0, 0, 0
    for old, new in zip_longest(before, after, fillvalue=missing):
        if old is missing or new is missing:
            raise ValueError('Raw RGB sequences must have the same nonzero frame count')
        count += 1
        old, new = memoryview(old).cast('B'), memoryview(new).cast('B')
        if not len(old) or len(old) != len(new) or len(old) % 3:
            raise ValueError('Each raw RGB frame must have equal nonzero RGB byte length')
        # Length prefixes avoid treating a changed frame partition as identical.
        old_hash.update(len(old).to_bytes(8, 'little')); old_hash.update(old)
        new_hash.update(len(new).to_bytes(8, 'little')); new_hash.update(new)
        total += len(old)
        for left, right in zip(old, new):
            difference = abs(left - right)
            squared_error += difference * difference
            max_absolute = max(max_absolute, difference)
    if not count: raise ValueError('Raw RGB sequences must have the same nonzero frame count')
    mse = squared_error / total
    return {'frames': count, 'rgb_bytes': total, 'exact': squared_error == 0,
            'mse_8bit': mse, 'max_absolute_8bit': max_absolute,
            'psnr_db': None if mse == 0 else 10 * math.log10(255 ** 2 / mse),
            'before_sha256': old_hash.hexdigest(), 'after_sha256': new_hash.hexdigest(),
            'scope': 'raw final RGB numerical comparison; semantic/temporal quality UNKNOWN'}

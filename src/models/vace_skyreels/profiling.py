"""Optional native profiling for inspected Wan VACE stages.

Wall timings are inexpensive and include synchronous CPU/offload work. CUDA
events are opt-in: they measure a stream interval (possibly including CPU gaps),
not kernel busy time. A single synchronize at report time resolves events. A
Kineto trace is also opt-in because profiling itself changes timing and memory.
This module imports no Torch until a NativeProfiler is explicitly constructed.
"""
from contextlib import AbstractContextManager, contextmanager
from functools import wraps
from pathlib import Path
import sys

from core.benchmark import BenchmarkRecorder


class NativeProfiler(AbstractContextManager):
    def __init__(self, workload=None, *, event=None, cuda_events=False, trace_path=None, torch_module=None):
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        self.recorder = BenchmarkRecorder(workload)
        self.event = event
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.cuda_available = bool(self.torch.cuda.is_available())
        self.cuda_events = bool(cuda_events and self.cuda_available)
        self._intervals = []
        self._cuda_resolved = False
        self._restores = []
        self._trace = None
        self._kineto_summary = None
        self._report = None
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError('NativeProfiler cannot be entered twice')
        self._entered = True
        if self.cuda_available:
            self.torch.cuda.reset_peak_memory_stats()
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            activities = [self.torch.profiler.ProfilerActivity.CPU]
            if self.cuda_available:
                activities.append(self.torch.profiler.ProfilerActivity.CUDA)
            self._trace = self.torch.profiler.profile(activities=activities,
                record_shapes=False, profile_memory=True, with_stack=False)
            self._trace.__enter__()
        return self

    @contextmanager
    def span(self, name, *, cuda=False):
        pair = None
        if self.cuda_events and cuda:
            pair = (self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True))
            pair[0].record()
        with self.recorder.span(name):
            try:
                yield
            finally:
                if pair is not None:
                    pair[1].record()
                    self._intervals.append((name, *pair))
                    self._cuda_resolved = False

    def record_transfer(self, direction, nbytes, *, kind='tensor'):
        """Count only transfers explicitly observed by the caller, not estimates."""
        if direction not in ('cpu_to_cuda', 'cuda_to_cpu', 'cuda_to_cuda'):
            raise ValueError('Unsupported transfer direction')
        self.recorder.counter('transfer.' + kind + '.' + direction, nbytes=nbytes)

    def observe_event(self, event):
        self.recorder.observe_event(event)

    def annotate(self, name, value):
        if self._report is not None:
            raise RuntimeError('Completed benchmark metadata cannot be changed')
        self.recorder.annotate(name, value)
        return self

    def install(self, pipeline):
        """Measure native methods without changing arguments, results or hooks."""
        if self._restores:
            raise RuntimeError('Profiler methods already installed')
        for owner, method, label, cuda in (
            (pipeline, '_get_t5_prompt_embeds', 'prompt_encoding', False),
            (pipeline, 'preprocess_conditions', 'conditioning_preprocess', True),
            (pipeline, 'prepare_video_latents', 'conditioning_vae', True),
            (pipeline, 'prepare_masks', 'conditioning_masks', True),
            (pipeline, 'prepare_latents', 'noise_latents', True),
            (pipeline.vae, 'encode', 'vae_encode', True),
            (pipeline.vae, 'decode', 'vae_decode', True),
            (pipeline.transformer, 'forward', 'transformer', True),
            (pipeline.scheduler, 'step', 'scheduler_step', True),
        ):
            original = getattr(owner, method)
            # Preserve the absence of an instance override when restoring.
            overridden = method in vars(owner)
            previous = vars(owner).get(method)
            @wraps(original)
            def measured(*args, _original=original, _label=label, _cuda=cuda, **kwargs):
                with self.span(_label, cuda=_cuda):
                    return _original(*args, **kwargs)
            setattr(owner, method, measured)
            self._restores.append((owner, method, overridden, previous))
        return self

    def _restore(self):
        for owner, method, overridden, previous in reversed(self._restores):
            if overridden:
                setattr(owner, method, previous)
            else:
                delattr(owner, method)
        self._restores.clear()

    def report(self):
        if self._report is not None:
            return self._report
        result = self.recorder.report()
        result.update(runtime={'python': sys.version.split()[0], 'torch': str(self.torch.__version__),
                               'cuda': self.torch.version.cuda},
                      profiling={'cuda_events': self.cuda_events, 'kineto_trace': str(self.trace_path) if self.trace_path else None},
                      cuda_stage_intervals=None, cuda_memory=None, kernel_profile=self._kineto_summary)
        if self.cuda_available:
            cuda = self.torch.cuda
            result['cuda_memory'] = {
                'allocated_bytes': cuda.memory_allocated(), 'reserved_bytes': cuda.memory_reserved(),
                'peak_allocated_bytes': cuda.max_memory_allocated(), 'peak_reserved_bytes': cuda.max_memory_reserved(),
                'device': cuda.current_device(), 'scope': 'native worker Torch allocator, current CUDA device',
            }
        if self._intervals:
            self._resolve_cuda()
            intervals = {}
            for name, start, end in self._intervals:
                value = intervals.setdefault(name, {'calls': 0, 'stream_elapsed_ms': 0.0})
                value['calls'] += 1
                value['stream_elapsed_ms'] += start.elapsed_time(end)
            result['cuda_stage_intervals'] = intervals
            result['cuda_timing_scope'] = 'recorded current-stream intervals, not summed GPU kernel busy time; stages overlap'
        return result

    def _resolve_cuda(self):
        if self._intervals and not self._cuda_resolved:
            self.torch.cuda.synchronize()
            self._cuda_resolved = True

    def finish(self, status='completed'):
        if self._report is None:
            # Wall duration must include outstanding measured CUDA work.
            self._resolve_cuda()
            self.recorder.finish(status)
            self._report = self.report()
            if self.event:
                self.event({'type': 'benchmark', 'report': self._report})
        return self._report

    def __exit__(self, exc_type, exc_value, traceback):
        self._restore()
        if self._trace is not None:
            try:
                self._trace.__exit__(exc_type, exc_value, traceback)
                self._trace.export_chrome_trace(str(self.trace_path))
                averages = []
                for operation in self._trace.key_averages():
                    averages.append({'name': operation.key, 'calls': operation.count,
                        'self_cpu_time_us': float(operation.self_cpu_time_total),
                        'self_device_time_us': float(getattr(operation, 'self_device_time_total', 0.0))})
                averages.sort(key=lambda value: (value['self_device_time_us'], value['self_cpu_time_us']), reverse=True)
                self._kineto_summary = {'top_operations': averages[:25],
                    'copy_operations': [value for value in averages if
                        'copy' in value['name'].lower() or value['name'] in ('aten::to', 'aten::_to_copy')],
                    'scope': 'Kineto operation counts/timings; copy direction and byte counts require explicit counters/trace inspection'}
            except Exception as profiling_error:
                if exc_value is None:
                    raise
                exc_value.add_note('Profiler trace failed: ' + str(profiling_error))
        try:
            self.finish('failed' if exc_type is not None else 'completed')
        except Exception as profiling_error:
            if exc_value is None:
                raise
            exc_value.add_note('Profiler report failed: ' + str(profiling_error))
        return False

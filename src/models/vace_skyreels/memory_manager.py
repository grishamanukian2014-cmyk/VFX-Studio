"""Memory admission for the inspected Accelerate 1.11 / Torch 2.8 runtime.

Parameter byte counts are lower bounds, not predicted activation peaks. The
reserve is deliberately conservative; a request can still require more memory.
This module imports no ML package until a weight cache is actually constructed.
"""
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import threading
import math
import os
import time

MIB = 1024 ** 2
GIB = 1024 ** 3


@dataclass(frozen=True)
class MemoryPlan:
    mode: str
    device: str
    activation_reserve_bytes: int
    ram_cache_bytes: int
    gpu_cache_bytes: int
    vae_resident: bool
    prefetch: bool
    reason: str

    def as_dict(self):
        return asdict(self)


def choose_memory_plan(*, free_vram_bytes, total_vram_bytes,
                       transformer_bytes, vae_bytes, text_encoder_bytes,
                       available_ram_bytes, largest_layer_bytes=0,
                       ram_limit_bytes=0, device='cuda:0', mode='adaptive',
                       activation_reserve_bytes=None):
    """Choose a conservative regime without creating a CUDA allocation.

    Budgets depend on free memory and the caller's activation estimate; there is
    no fixed GPU-size profile. available_ram_bytes must be measured *after*
    component loading and limited to remaining worker headroom when applicable.
    Multi-GPU sharding is not inferred from the number of visible GPUs.
    """
    values = (free_vram_bytes, total_vram_bytes, transformer_bytes, vae_bytes,
              text_encoder_bytes, available_ram_bytes, largest_layer_bytes,
              ram_limit_bytes)
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError('Memory byte counts must be non-negative integers')
    if mode not in ('adaptive', 'sequential', 'model', 'none'):
        raise ValueError('Unsupported residency mode')
    if free_vram_bytes > total_vram_bytes:
        raise ValueError('Free VRAM exceeds total VRAM')
    reserve = (max(2*GIB, total_vram_bytes//4) if
               activation_reserve_bytes is None else activation_reserve_bytes)
    if type(reserve) is not int or reserve < 0:
        raise ValueError('Activation reserve must be a non-negative byte count')
    # Never consume Windows' last RAM just to avoid a checkpoint read.
    ram_cache = min(transformer_bytes, max(0, available_ram_bytes-2*GIB)//4)
    if ram_limit_bytes:
        ram_cache = min(ram_cache, ram_limit_bytes//8)
    all_parameters = transformer_bytes + vae_bytes + text_encoder_bytes
    largest_component_phase = max(transformer_bytes + vae_bytes, text_encoder_bytes)
    selected = mode
    reason = 'Explicit residency mode; parameter lower bounds do not guarantee inference fit'
    if mode == 'adaptive':
        if all_parameters + reserve <= free_vram_bytes:
            selected, reason = 'none', 'All component parameters plus activation reserve fit'
        elif largest_component_phase + reserve <= free_vram_bytes:
            selected, reason = 'model', 'Transformer and VAE parameters plus reserve fit; component offload'
        else:
            selected, reason = 'sequential', 'Full transformer does not fit with reserve; bounded weight cache'
    if selected == 'none' and all_parameters + reserve > free_vram_bytes:
        raise MemoryError('Full GPU residency requires all component parameters plus activation reserve')
    if selected == 'model' and largest_component_phase + reserve > free_vram_bytes:
        raise MemoryError('Component residency requires transformer + VAE parameters plus activation reserve')
    resident_vae = (selected == 'sequential' and
                    vae_bytes + largest_layer_bytes + reserve <= free_vram_bytes)
    gpu_cache = 0
    if selected == 'sequential':
        slack = free_vram_bytes - reserve - largest_layer_bytes - (vae_bytes if resident_vae else 0)
        gpu_cache = min(transformer_bytes, max(0, slack)//2)
    return MemoryPlan(selected, device, reserve, ram_cache, gpu_cache,
                      resident_vae, gpu_cache >= 16*MIB and ram_cache >= 16*MIB, reason)


def load_resident_weights(module, source, device):
    """Fill a meta skeleton directly on CUDA using one CPU parameter at a time.

    The caller must validate checkpoint conversion and VRAM admission first. The
    skeleton's exact per-parameter dtype (including FP32 exceptions) is retained.
    No full CPU state dict, quantization, hook or backing RAM weight copy is kept.
    A failed allocation raises normally; the adapter owns partial-model cleanup.
    """
    import torch
    from accelerate.utils import set_module_tensor_to_device
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('Resident inference loading requires a CUDA device')
    parameters = dict(module.named_parameters())
    if set(parameters) != set(source):
        raise ValueError('Resident checkpoint keys differ from the meta skeleton')
    if any(parameter.device.type != 'meta' for parameter in parameters.values()):
        raise ValueError('Resident loader requires an entirely meta parameter skeleton')
    transferred = 0
    with torch.inference_mode():
        for name, parameter in parameters.items():
            value = source[name]
            if value.shape != parameter.shape:
                raise ValueError(f'Resident checkpoint shape differs for {name}')
            set_module_tensor_to_device(module, name, device, value=value,
                dtype=parameter.dtype, non_blocking=False, clear_cache=False)
            transferred += parameter.numel()*parameter.element_size()
            del value
        # init_empty_weights() leaves Wan's nonpersistent rotary buffers on CPU.
        # All parameters are already on their final device, so this moves only
        # those buffers and performs no model-sized copy or dtype conversion.
        module.to(device)
    check = getattr(source, 'validate_identity', None)
    if check: check()
    module.eval().requires_grad_(False)
    return transferred


class CachedWeights(Mapping):
    """Immutable weights map with bounded, scan-resistant RAM/GPU caches.

    Accelerate casts every map value to the meta parameter dtype. Therefore the
    cache requires the exact per-parameter dtypes, including FP32 exceptions.
    Admission preserves repeatedly used entries instead of letting a 35 GB scan
    evict every previous entry. LRU eviction is used only when budgets shrink or
    memory pressure requires release. There is no GPU-to-CPU copy on eviction:
    the immutable checkpoint remains the authoritative source.

    Optional prefetch learns next-key transitions from actual hook accesses. It
    has one background task, a dedicated CUDA copy stream, event waits before
    consumption, record_stream on consumers, and pinned-source lifetime until
    the transfer event completes. Enabled only when the admission budgets fit.
    """
    def __init__(self, source, parameter_dtypes, *, device='cuda:0',
                 ram_budget_bytes=0, gpu_budget_bytes=0,
                 activation_reserve_bytes=0, prefetch=False,
                 prefetch_order=None):
        import torch
        if set(parameter_dtypes) != set(source):
            raise ValueError('Cache dtypes must exactly match checkpoint keys')
        for value in (ram_budget_bytes, gpu_budget_bytes, activation_reserve_bytes):
            if type(value) is not int or value < 0:
                raise ValueError('Cache budgets must be non-negative integers')
        self.source, self.dtypes = source, dict(parameter_dtypes)
        self.device = torch.device(device)
        if gpu_budget_bytes and self.device.type != 'cuda':
            raise ValueError('GPU weight cache requires a CUDA device')
        self.ram_budget, self.gpu_budget = ram_budget_bytes, gpu_budget_bytes
        self.reserve = activation_reserve_bytes
        self._ram, self._gpu = OrderedDict(), OrderedDict()
        self._gpu_used = set()
        self._ram_bytes = self._gpu_bytes = 0
        self._staging_bytes = 0
        self._staging_keys = set()
        self._lock = threading.RLock()
        self._pending = None
        self._successor, self._previous = {}, None
        self._closed = False
        self._ram_check_time = 0.0
        self._gpu_check_time = 0.0
        self._ram_pressure_latched = False
        self._ram_limit_bytes = int(os.environ.get('VFX_RAM_LIMIT_BYTES', '0'))
        if self._ram_limit_bytes < 0:
            raise ValueError('VFX_RAM_LIMIT_BYTES must be non-negative')
        initial = getattr(source, 'snapshot', None)
        self._source_start = initial() if initial is not None else {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='vfx-weight-prefetch') if prefetch else None
        self._stream = torch.cuda.Stream(device=self.device) if prefetch and self.device.type == 'cuda' else None
        self._stats = {key: 0 for key in ('requests', 'ram_hits', 'gpu_hits',
            'source_reads', 'source_bytes', 'h2d_bytes', 'h2d_avoided_bytes',
            'prefetch_submitted', 'prefetch_used', 'prefetch_pin_failures',
            'gpu_evictions', 'ram_evictions')}
        if prefetch_order is not None:
            order = tuple(prefetch_order)
            if len(set(order)) != len(order) or set(order) != set(source):
                raise ValueError('Prefetch order must contain each checkpoint key once')
            self._successor.update(zip(order, order[1:]))

    def __len__(self): return len(self.source)
    def __iter__(self): return iter(self.source)
    def __contains__(self, key): return key in self.source

    @staticmethod
    def _bytes(value): return value.numel()*value.element_size()

    def _available_cuda_bytes(self):
        """Include allocator-owned free blocks, without synchronizing the GPU.

        mem_get_info alone excludes PyTorch's unused reserved blocks. Treating
        those blocks as unavailable makes a warmed pipeline discard its useful
        weight cache even though later activations can reuse the same storage.
        Fragmentation can still prevent a particular allocation; its OOM is
        caught by the optional admission path below.
        """
        import torch
        free, _ = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        return free + max(0, reserved-allocated)

    def _check_source(self):
        check = getattr(self.source, 'validate_identity', None)
        if check: check()

    def _cpu_value(self, key):
        with self._lock:
            if key in self._ram:
                self._stats['ram_hits'] += 1
                self._ram.move_to_end(key)
                return self._ram[key]
        value = self.source[key].to(device='cpu', dtype=self.dtypes[key])
        size = self._bytes(value)
        with self._lock:
            self._stats['source_reads'] += 1
            self._stats['source_bytes'] += size
            if (not self._ram_pressure_latched and key not in self._ram and
                    size <= self.ram_budget-self._ram_bytes):
                self._ram[key] = value
                self._ram_bytes += size
        return value

    def _gpu_value(self, key, cpu_value, *, asynchronous=False):
        import torch
        size = self._bytes(cpu_value)
        with self._lock:
            self._release_staging()
            if key in self._gpu:
                return self._gpu[key]
            if size > self.gpu_budget-self._gpu_bytes:
                return None
            free = self._available_cuda_bytes()
            if free < self.reserve + size:
                return None
            try:
                if (asynchronous and self._stream is not None and
                        size <= min(256*MIB, self.ram_budget)//2-self._staging_bytes):
                    # Pin a single source, not the entire RAM cache. Keep the
                    # reference until this transfer's event has completed.
                    try:
                        pinned = cpu_value.pin_memory()
                    except RuntimeError:
                        # Pinned host allocation is an optional optimization.
                        # An unavailable pin budget must not fail valid inference;
                        # ordinary synchronous H2D remains supported.
                        self._stats['prefetch_pin_failures'] += 1
                        pinned = None
                    if pinned is not None:
                        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
                            gpu = pinned.to(self.device, non_blocking=True)
                            event = torch.cuda.Event()
                            event.record(self._stream)
                        entry = (gpu, event, pinned)
                        self._staging_bytes += size
                        self._staging_keys.add(key)
                    else:
                        entry = (cpu_value.to(self.device), None, None)
                else:
                    gpu = cpu_value.to(self.device)
                    entry = (gpu, None, None)
            except torch.cuda.OutOfMemoryError:
                # This optional cache must not turn a valid sequential run
                # into an OOM. The foreground hook will perform its normal copy.
                return None
            self._gpu[key] = entry
            self._gpu_bytes += size
            self._stats['h2d_bytes'] += size
            return entry

    def _release_staging(self):
        # This method is called under the cache lock. CUDA events protect every
        # pinned source until DMA completion; at most 128 MiB staging is owned.
        for key in tuple(self._staging_keys):
            entry = self._gpu[key]
            if entry[1] is not None and entry[1].query():
                self._staging_bytes -= self._bytes(entry[0])
                self._staging_keys.discard(key)
                self._gpu[key] = (entry[0], None, None)

    def _prefetch(self, key):
        with self._lock:
            if self._closed: return
        self._check_source()
        value = self._cpu_value(key)
        self._gpu_value(key, value, asynchronous=True)

    def _prefetch_can_fit(self, key):
        import torch
        entries = getattr(self.source, 'entries', {})
        if key not in entries: return False
        size = math.prod(entries[key]['shape'])*torch.empty((), dtype=self.dtypes[key]).element_size()
        # An uncacheable speculative read would only add I/O. Never issue it.
        return (key not in self._ram and size <= self.ram_budget-self._ram_bytes or
                key not in self._gpu and size <= self.gpu_budget-self._gpu_bytes)

    def __getitem__(self, key):
        import torch
        if key not in self.source: raise KeyError(key)
        self._check_source()
        self._check_ram_pressure()
        self.relieve_pressure()
        with self._lock:
            if self._closed: raise RuntimeError('Weight cache is closed')
            self._stats['requests'] += 1
            pending = self._pending
        if pending is not None and pending[0] == key:
            pending[1].result()
            with self._lock:
                self._pending = None
                self._stats['prefetch_used'] += 1
        with self._lock:
            entry = self._gpu.get(key)
            if entry is not None:
                self._gpu.move_to_end(key)
                self._stats['gpu_hits'] += 1
                if key in self._gpu_used:
                    self._stats['h2d_avoided_bytes'] += self._bytes(entry[0])
        if entry is None:
            cpu = self._cpu_value(key)
            entry = self._gpu_value(key, cpu)
            if entry is None:
                # Measured map requests; bytes copied by Accelerate's hook.
                if self.device.type == 'cuda':
                    with self._lock: self._stats['h2d_bytes'] += self._bytes(cpu)
                result = cpu
            else:
                result = entry[0]
        else:
            result = entry[0]
        if entry is not None:
            stream = torch.cuda.current_stream(self.device)
            if entry[1] is not None:
                stream.wait_event(entry[1])
                # release pinned RAM only after DMA has actually completed.
                if entry[1].query():
                    with self._lock:
                        # Another completed transfer cleanup may have removed
                        # the pinned source already; do not count it twice.
                        if self._gpu[key][1] is not None:
                            self._staging_bytes -= self._bytes(entry[0])
                            self._staging_keys.discard(key)
                            self._gpu[key] = (entry[0], None, None)
            result.record_stream(stream)
            with self._lock: self._gpu_used.add(key)
        with self._lock:
            if self._previous is not None: self._successor[self._previous] = key
            self._previous = key
            following = self._successor.get(key)
            if self._pool is not None and following is not None and following != key:
                if self._pending is None or self._pending[1].done():
                    if self._pending is not None:
                        self._pending[1].result()  # Never conceal background errors.
                    if following not in self._gpu and self._prefetch_can_fit(following):
                        self._pending = (following, self._pool.submit(self._prefetch, following))
                        self._stats['prefetch_submitted'] += 1
        return result

    def trim(self, *, ram_budget_bytes=None, gpu_budget_bytes=None):
        """Release least recently used cached references; no D2H transfer."""
        if self._pool is not None and self._pending is not None:
            self._pending[1].result()
            self._pending = None
        with self._lock:
            for name, value in (('ram_budget', ram_budget_bytes), ('gpu_budget', gpu_budget_bytes)):
                if value is not None:
                    if type(value) is not int or value < 0: raise ValueError('Invalid cache budget')
                    setattr(self, name, value)
            while self._gpu_bytes > self.gpu_budget:
                key, entry = self._gpu.popitem(last=False)
                self._gpu_used.discard(key)
                self._staging_keys.discard(key)
                if entry[1] is not None:
                    entry[1].synchronize()
                    self._staging_bytes -= self._bytes(entry[0])
                self._gpu_bytes -= self._bytes(entry[0])
                self._stats['gpu_evictions'] += 1
            while self._ram_bytes > self.ram_budget:
                _, value = self._ram.popitem(last=False)
                self._ram_bytes -= self._bytes(value)
                self._stats['ram_evictions'] += 1

    def relieve_pressure(self, *, force=False):
        """Trim under GPU pressure, sampling once a second rather than per weight.

        Admission still checks headroom before each new cached GPU allocation.
        No unconditional empty_cache or per-layer synchronization is needed.
        """
        now = time.monotonic()
        if not force and now-self._gpu_check_time < 1: return
        self._gpu_check_time = now
        if self.gpu_budget:
            free = self._available_cuda_bytes()
            if free < self.reserve:
                self.trim(gpu_budget_bytes=max(0, self._gpu_bytes-(self.reserve-free)))

    def _check_ram_pressure(self):
        """Sample native RAM once a second; stop admission after pressure.

        psutil is an installed Accelerate dependency. A pressure episode only
        shrinks this cache; it does not repeatedly evict and refill it while
        Windows is paging. A new cache/request policy can restore a budget.
        """
        now = time.monotonic()
        if now-self._ram_check_time < 1 or not self.ram_budget: return
        self._ram_check_time = now
        import psutil
        available = psutil.virtual_memory().available
        target = self._ram_bytes
        pressure = available < 2*GIB
        if pressure:
            target = max(0, target-(2*GIB-available))
        if self._ram_limit_bytes:
            headroom = self._ram_limit_bytes-psutil.Process().memory_info().rss
            margin = min(256*MIB, self._ram_limit_bytes//16)
            if headroom < margin:
                target = min(target, max(0, self._ram_bytes+headroom-margin))
                pressure = True
        if pressure:
            self._ram_pressure_latched = True
            self.trim(ram_budget_bytes=target)

    def snapshot(self):
        with self._lock:
            source = getattr(self.source, 'snapshot', None)
            disk = ({key: value-self._source_start.get(key, 0) for key, value in source().items()}
                    if source is not None else {})
            return {**self._stats, **disk, 'ram_cache_bytes': self._ram_bytes,
                    'gpu_cache_bytes': self._gpu_bytes,
                    'ram_budget_bytes': self.ram_budget,
                    'gpu_budget_bytes': self.gpu_budget,
                    'pinned_staging_bytes': self._staging_bytes,
                    'ram_pressure_latched': self._ram_pressure_latched,
                    'prefetch_enabled': self._pool is not None}

    def close(self):
        with self._lock: self._closed = True
        pending = self._pending
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._pending = None
        self.trim(ram_budget_bytes=0, gpu_budget_bytes=0)
        self._stream = None
        self._successor.clear()
        if pending is not None and not pending[1].cancelled():
            pending[1].result()

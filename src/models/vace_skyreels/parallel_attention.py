"""Opt-in, attention-head parallelism for the inspected Diffusers 0.35.1 Wan.

Weights, projections, normalization, RoPE, FFN and VAE stay on the primary GPU.
Only independent SDPA heads execute on the additional, exclusively assigned
CUDA devices. This is not model sharding or a guaranteed latency improvement.

The original Apache-2.0 Diffusers WanAttnProcessor bytecode performs all of its
original math. Its dispatch function is rebound in a private globals mapping;
no global monkeypatch, copied normalization or custom approximation is used.
Upstream: diffusers/models/transformers/transformer_wan.py, version 0.35.1.
"""
from importlib.metadata import version
from types import FunctionType


def environment_settings(environment):
    """Internal execution placement, never a user prompt/backend option."""
    enabled = environment.get('VFX_PARALLEL_ATTENTION', '0')
    if enabled not in ('0', '1'):
        raise ValueError('VFX_PARALLEL_ATTENTION must be 0 or 1')
    if enabled == '0':
        return None
    try:
        devices = tuple(int(item.strip()) for item in environment.get('VFX_ATTENTION_DEVICES', '').split(','))
        minimum = int(environment.get('VFX_PARALLEL_MIN_TOKENS', '1024'))
    except ValueError as error:
        raise ValueError('Invalid internal parallel attention placement') from error
    if len(devices) not in (2,4,8) or devices != tuple(range(len(devices))):
        raise ValueError('Parallel attention requires a reserved local CUDA group starting at device 0')
    if not 1 <= minimum <= 1000000:
        raise ValueError('Invalid parallel attention threshold')
    return devices, minimum


def cuda_group_configuration(devices, min_tokens):
    """Fail before loading weights if this reserved group cannot communicate."""
    import torch
    if (not isinstance(devices, (tuple,list)) or len(devices) not in (2,4,8) or
            any(type(item) is not int or item < 0 for item in devices) or
            len(set(devices)) != len(devices)):
        raise ValueError('Invalid parallel attention CUDA group')
    if not torch.cuda.is_available() or max(devices) >= torch.cuda.device_count():
        raise RuntimeError('Reserved parallel-attention CUDA devices are unavailable')
    primary = devices[0]
    for device in devices[1:]:
        if not (torch.cuda.can_device_access_peer(primary, device)
                and torch.cuda.can_device_access_peer(device, primary)):
            raise RuntimeError('Parallel attention requires bidirectional CUDA peer access; '
                               f'cuda:{primary} and cuda:{device} cannot access each other')
    return {'mode':'attention_heads','devices':list(devices),'min_tokens':min_tokens,
            'hardware':[{'device':device,'name':torch.cuda.get_device_name(device),
                         'capability':list(torch.cuda.get_device_capability(device))} for device in devices]}


def head_ranges(heads, parts):
    if type(heads) is not int or type(parts) is not int or heads < 1 or parts < 1 or heads % parts:
        raise ValueError('Attention heads must be evenly divisible by the reserved GPU count')
    width = heads // parts
    return tuple((start, start+width) for start in range(0, heads, width))


def head_mask(mask, start, stop, heads):
    """Keep shared SDPA masks shared; slice only an explicit head dimension."""
    if mask is not None and mask.ndim >= 3 and mask.shape[-3] == heads:
        return mask[..., start:stop, :, :]
    return mask


def reference_split_attention(query, key, value, *, parts, dispatch, **kwargs):
    """CPU-testable exact partition identity; not a parallel hardware backend."""
    import torch
    outputs = []
    for start, stop in head_ranges(query.shape[2], parts):
        options = dict(kwargs)
        options['attn_mask'] = head_mask(options.get('attn_mask'), start, stop, query.shape[2])
        outputs.append(dispatch(query[:, :, start:stop], key[:, :, start:stop],
                                value[:, :, start:stop], **options))
    return torch.cat(outputs, dim=2)


class CudaHeadAttention:
    """Own one bounded in-flight head batch and peer-device CUDA streams.

    Strong references retain source and peer allocations until a primary-stream
    event proves all output copies finished. This avoids recording a foreign
    device's stream against a tensor allocator and bounds memory between layers.
    The next attention call/flush waits only for that batch, not every GPU.
    """
    def __init__(self, devices, *, dispatch, min_tokens=1024):
        import torch
        if type(min_tokens) is not int or min_tokens < 0:
            raise ValueError('min_tokens must be a non-negative integer')
        self.configuration = cuda_group_configuration(devices, min_tokens)
        self.devices, self.dispatch, self.min_tokens = tuple(devices), dispatch, min_tokens
        self._streams, self._inflight = {}, None
        self.closed = False
        self.parallel_calls = self.single_calls = self.peer_bytes = 0
        primary = self.devices[0]
        for device in self.devices[1:]:
            with torch.cuda.device(device):
                self._streams[device] = torch.cuda.Stream(device=device)

    def flush(self):
        pending, self._inflight = self._inflight, None
        if pending is not None:
            # Keep roots alive even when synchronize raises on a failed kernel.
            try:
                pending[0].synchronize()
            except BaseException:
                self._inflight = pending
                raise

    def begin_request(self):
        self.flush()
        self.parallel_calls = self.single_calls = self.peer_bytes = 0
        import torch
        for device in self.devices[1:]:
            torch.cuda.reset_peak_memory_stats(device)

    def snapshot(self):
        import torch
        self.flush()
        return {'mode': 'attention_heads', 'devices': list(self.devices), 'min_tokens': self.min_tokens,
                'parallel_calls': self.parallel_calls, 'single_calls': self.single_calls,
                'peer_bytes': self.peer_bytes,
                'scope': 'SDPA heads only; weights/projections/FFN/VAE remain on the primary GPU',
                'secondary_cuda_memory': [{'device': device,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)} for device in self.devices[1:]]}

    def close(self):
        self.flush()
        self._streams.clear()
        self.closed = True

    def __call__(self, query, key, value, *, attn_mask=None, dropout_p=0.0,
                 is_causal=False, backend=None, **kwargs):
        if self.closed:
            raise RuntimeError('Parallel-attention handle is closed')
        options = dict(attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, backend=backend, **kwargs)
        if min(query.shape[1], key.shape[1]) < self.min_tokens:
            self.single_calls += 1
            return self.dispatch(query, key, value, **options)
        import torch
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError('Wan parallel attention expects [batch, sequence, heads, head_dim] tensors')
        if dropout_p != 0.0 or is_causal or kwargs:
            raise ValueError('Only the inspected deterministic non-causal Wan attention dispatch is supported')
        primary = self.devices[0]
        target = torch.device('cuda', primary)
        if any(tensor.device != target for tensor in (query, key, value)):
            raise ValueError('Wan query/key/value must reside on the reserved primary CUDA GPU')
        if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError('Unsupported parallel-attention dtype')
        if key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError('Parallel attention requires matching query/key/value precision')
        if key.shape[2] != query.shape[2] or value.shape[2] != query.shape[2]:
            raise ValueError('Grouped-query attention is not supported by this Wan adapter')
        if attn_mask is not None and attn_mask.device != target:
            raise ValueError('Wan attention mask must reside on the primary GPU')
        ranges = head_ranges(query.shape[2], len(self.devices))
        self.flush()
        source_stream = torch.cuda.current_stream(primary)
        ready = torch.cuda.Event()
        ready.record(source_stream)
        peers = []
        roots = [query, key, value, attn_mask, ready]
        try:
            # Queue peer work first so it overlaps the local primary head group.
            for device, (start, stop) in zip(self.devices[1:], ranges[1:]):
                if query.dtype == torch.bfloat16:
                    with torch.cuda.device(device):
                        if not torch.cuda.is_bf16_supported(including_emulation=False):
                            raise RuntimeError(f'cuda:{device} does not support native BF16 attention')
                stream = self._streams[device]
                with torch.cuda.device(device), torch.cuda.stream(stream):
                    stream.wait_event(ready)
                    q = query[:, :, start:stop].to(device=device, non_blocking=True)
                    k = key[:, :, start:stop].to(device=device, non_blocking=True)
                    v = value[:, :, start:stop].to(device=device, non_blocking=True)
                    mask = head_mask(attn_mask, start, stop, query.shape[2])
                    if mask is not None:
                        mask = mask.to(device=device, non_blocking=True)
                    peer_output = self.dispatch(q, k, v, attn_mask=mask,
                        dropout_p=0.0, is_causal=False, backend=backend)
                    done = torch.cuda.Event()
                    done.record(stream)
                    roots.extend((q, k, v, mask, peer_output, done))
                    self.peer_bytes += sum(t.numel()*t.element_size() for t in (q, k, v, peer_output))
                    if mask is not None:
                        self.peer_bytes += mask.numel()*mask.element_size()
                    peers.append((device, peer_output, done))
            start, stop = ranges[0]
            outputs = [self.dispatch(query[:, :, start:stop], key[:, :, start:stop], value[:, :, start:stop],
                attn_mask=head_mask(attn_mask, start, stop, query.shape[2]),
                dropout_p=0.0, is_causal=False, backend=backend)]
            with torch.cuda.device(primary), torch.cuda.stream(source_stream):
                for device, peer_output, done in peers:
                    # Cross-device Tensor.to uses the source device's current
                    # stream. Keep that stream explicitly bound to the peer
                    # SDPA stream, rather than accidentally using its default.
                    stream = self._streams[device]
                    with torch.cuda.device(device), torch.cuda.stream(stream):
                        stream.wait_event(done)
                        gathered = peer_output.to(device=target, non_blocking=True)
                        copied = torch.cuda.Event()
                        copied.record(stream)
                    source_stream.wait_event(copied)
                    outputs.append(gathered)
                    roots.append(copied)
                result = torch.cat(outputs, dim=2)
                finished = torch.cuda.Event()
                finished.record(source_stream)
            self._inflight = (finished, roots+outputs)
            self.parallel_calls += 1
            return result
        except BaseException:
            # Drain only streams owned by this call before dropping referenced
            # tensors. The caller treats inference failure as a failed job.
            for stream in self._streams.values():
                stream.synchronize()
            source_stream.synchronize()
            raise


class WanHeadParallelProcessor:
    def __init__(self, native_call, attention_backend):
        self._native_call, self._attention_backend = native_call, attention_backend

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, rotary_emb=None):
        return self._native_call(self, attn, hidden_states, encoder_hidden_states,
                                 attention_mask, rotary_emb)


def _processor_for_dispatch(dispatch, attention_backend):
    """Bind a private dispatch while retaining the installed native Wan math."""
    from diffusers.models.transformers.transformer_wan import WanAttnProcessor
    native = WanAttnProcessor.__call__
    if 'dispatch_attention_fn' not in native.__code__.co_names:
        raise RuntimeError('Installed Wan attention differs from the inspected dispatch contract')
    namespace = dict(native.__globals__)
    namespace['dispatch_attention_fn'] = dispatch
    call = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__)
    call.__kwdefaults__ = native.__kwdefaults__
    return WanHeadParallelProcessor(call, attention_backend)


class ParallelAttentionHandle:
    def __init__(self, runner, restores, transformer):
        self.runner, self.restores, self.transformer = runner, restores, transformer

    def snapshot(self): return self.runner.snapshot()
    def flush(self): self.runner.flush()
    def begin_request(self): self.runner.begin_request()

    def close(self):
        try:
            self.runner.close()
        finally:
            for module, processor in self.restores:
                module.set_processor(processor)
            self.restores.clear()
            if self.transformer is not None:
                delattr(self.transformer, '_vfx_parallel_attention_config')
                self.transformer = None


def install_parallel_attention(transformer, devices, *, min_tokens=1024, event=None):
    if version('diffusers') != '0.35.1':
        raise RuntimeError('Parallel Wan attention is validated against Diffusers 0.35.1 only')
    from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    if hasattr(transformer, '_vfx_parallel_attention_config'):
        raise ValueError('Transformer already has a parallel-attention configuration')
    modules = [module for module in transformer.modules() if isinstance(module, WanAttention)]
    if not modules:
        raise ValueError('Transformer has no inspected Wan attention modules')
    for module in modules:
        if type(module.processor) is not WanAttnProcessor:
            raise ValueError('Parallel attention requires original WanAttnProcessor instances')
        head_ranges(module.heads, len(devices))
    runner = CudaHeadAttention(devices, dispatch=dispatch_attention_fn, min_tokens=min_tokens)
    restores = []
    try:
        for module in modules:
            original = module.processor
            module.set_processor(_processor_for_dispatch(runner, original._attention_backend))
            restores.append((module, original))
    except BaseException:
        for module, original in restores:
            module.set_processor(original)
        runner.close()
        raise
    transformer._vfx_parallel_attention_config = runner.configuration
    handle = ParallelAttentionHandle(runner, restores, transformer)
    if event:
        event('Экспериментальное распределение SDPA heads между выделенными GPU',
              parallel_attention={'devices':list(devices),'min_tokens':min_tokens,
                                  'scope':'attention only; primary GPU retains model weights'})
    return handle

"""Inspected Diffusers 0.35.1 / Accelerate 1.11 CPU-text/offload paths."""
import torch
from diffusers import WanVACEPipeline


class LowMemoryWanVACEPipeline(WanVACEPipeline):
    # CPU-text and hybrid residency keep BF16 UMT5 on CPU and transfer only its
    # final embeddings. The adapter selects this path from workload/hardware.
    _exclude_from_cpu_offload = ['text_encoder']

    @property
    def _execution_device(self):
        # Diffusers' generic discovery can return pipeline.device (meta) when
        # the transformer is streamed but a resident VAE has no offload hook.
        # The adapter/offload installer knows the actual execution GPU exactly.
        target = vars(self).get('_vfx_execution_device')
        return torch.device(target) if target is not None else super()._execution_device

    def _get_t5_prompt_embeds(self, prompt=None, num_videos_per_prompt=1,
                             max_sequence_length=226, device=None, dtype=None):
        target = device or self._execution_device
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
        prompts = [prompt] if isinstance(prompt, str) else prompt
        tokens = self.tokenizer([prompt_clean(p) for p in prompts], padding=True,
            truncation=True, max_length=max_sequence_length, add_special_tokens=True,
            return_attention_mask=True, return_tensors='pt')
        length = int(tokens.attention_mask.sum(dim=1).max())
        # UMT5 masks padding keys. Compute only valid tokens, then restore the
        # exact zero-padded conditioning length expected by the video transformer.
        value = super()._get_t5_prompt_embeds(prompt, num_videos_per_prompt, length,
            device=torch.device('cpu'), dtype=self.text_encoder.dtype)
        if not torch.isfinite(value).all(): raise RuntimeError('UMT5 produced non-finite prompt embeddings')
        value = torch.nn.functional.pad(value, (0, 0, 0, max_sequence_length-length))
        return value.to(device=target, dtype=self.transformer.dtype)


def install_offload(pipeline, transformer_weights, event=None, *, plan=None):
    from accelerate import cpu_offload
    # Explicitly leave the text encoder on CPU. The pipeline convenience method
    # moves excluded modules to CUDA, so it is intentionally not used here.
    device = torch.device(plan.device if plan is not None else 'cuda:0')
    pipeline._vfx_execution_device = device
    cache = None
    if plan is not None:
        from .memory_manager import CachedWeights
        dtypes = {name: parameter.dtype for name, parameter in pipeline.transformer.named_parameters()}
        cache = CachedWeights(transformer_weights, dtypes, device=device,
            ram_budget_bytes=plan.ram_cache_bytes, gpu_budget_bytes=plan.gpu_cache_bytes,
            activation_reserve_bytes=plan.activation_reserve_bytes,
            prefetch=plan.prefetch, prefetch_order=tuple(dtypes))
        transformer_weights = cache
    for module, weights in ((pipeline.transformer, transformer_weights), (pipeline.vae, None)):
        if module is pipeline.vae and plan is not None and plan.vae_resident:
            module.to(device)
            continue
        cpu_offload(module, execution_device=device,
                    offload_buffers=bool(module._parameters), state_dict=weights)
        from .offload_hooks import optimize_offload_hooks
        optimized = optimize_offload_hooks(module)
        if event and optimized:
            event('Повторное использование CUDA allocator между параметрами',
                  optimized_offload_hooks=optimized)
    pipeline.vae.enable_tiling(tile_sample_min_height=128, tile_sample_min_width=128,
        tile_sample_stride_height=96, tile_sample_stride_width=96)
    pipeline.vae.enable_slicing()
    for module in (pipeline.transformer, pipeline.vae, pipeline.text_encoder):
        if module is None: continue
        module.eval()
        module.requires_grad_(False)
    torch.backends.cudnn.benchmark = False
    # encode/decode bypass Module.forward, so ordinary forward hooks miss them.
    from functools import wraps
    for name in ('encode', 'decode'):
        original = getattr(pipeline.vae, name)
        @wraps(original)
        def measured(*args, _original=original, _name=name, **kwargs):
            if event: event('Вычисления: vae.'+_name, component='vae.'+_name)
            result = _original(*args, **kwargs)
            if _name == 'decode':
                sample = result[0]
                if not torch.isfinite(sample).all():
                    raise RuntimeError('VAE decode produced non-finite pixels; refusing invalid output')
            if event: event('Завершено: vae.'+_name, component='vae.'+_name)
            return result
        setattr(pipeline.vae, name, measured)
    if event and plan is not None:
        event('Выбран режим размещения модели', memory_plan=plan.as_dict())
    # Adapter owns the cache lifetime; close it before allocator cleanup.
    return cache

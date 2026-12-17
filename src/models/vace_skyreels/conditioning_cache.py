"""Exact, bounded conditioning reuse for the inspected WanVACE implementation.

Keys are computed from CPU input bytes before CUDA work. Denoising results are
never patched or reused after a conditioning change. Persistent storage uses
safetensors, never pickle, and contains embeddings only (no model weights).
"""
from collections import OrderedDict
from functools import wraps
import hashlib
import json
from pathlib import Path
import os
import uuid


def identity_for_components(folder, checkpoint, dtype):
    """Cheap immutable-file identity; changing any component invalidates reuse."""
    import diffusers, transformers, torch
    folder = Path(folder)
    files = [Path(checkpoint)] + sorted(folder.rglob('*.json')) + sorted(folder.rglob('*.safetensors'))
    files += sorted((folder / 'tokenizer').glob('*'))
    records = []
    for path in files:
        if path.is_file():
            stat = path.stat()
            records.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return key({'files': records, 'dtype': dtype, 'diffusers': diffusers.__version__,
                'transformers': transformers.__version__, 'torch': str(torch.__version__), 'format': 1})


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def image_key(image):
    return None if image is None else key([image.mode, image.size, hashlib.sha256(image.tobytes()).hexdigest()])


class TensorStore:
    """Own a bounded set of immutable tensors; eviction never copies to RAM."""
    def __init__(self, cpu_bytes=64*1024**2, gpu_bytes=0, reserve_bytes=0):
        self.cpu_budget, self.gpu_budget, self.reserve = cpu_bytes, gpu_bytes, reserve_bytes
        self.entries = OrderedDict()
        self.cpu_size = self.gpu_size = 0
        self.hits = self.misses = self.h2d_bytes = self.d2h_bytes = 0

    def get(self, identity, device, dtype):
        import torch
        device = torch.device(device)
        if device.type == 'meta':
            raise RuntimeError('Conditioning requires a real CPU/CUDA execution device; got meta. '
                               'Check model offload/residency execution-device configuration.')
        entry = self.entries.get(identity)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        self.entries.move_to_end(identity)
        cpu, gpu = entry
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        if gpu is not None and gpu.device == device and gpu.dtype == dtype:
            return gpu
        if cpu is None:
            # A resident GPU entry intentionally has no duplicate RAM copy.
            # Different device/precision requests require a fresh semantic key.
            self.hits -= 1
            self.misses += 1
            return None
        result = cpu.to(device=device, dtype=dtype)
        if device.type == 'cuda':
            self.h2d_bytes += result.numel()*result.element_size()
            self._admit_gpu(identity, result)
        return result

    def _admit_gpu(self, identity, value):
        import torch
        size = value.numel()*value.element_size()
        if size <= self.gpu_budget-self.gpu_size and torch.cuda.mem_get_info(value.device)[0] >= self.reserve:
            cpu, old = self.entries[identity]
            if old is None:
                self.entries[identity] = (cpu, value)
                self.gpu_size += size

    def put(self, identity, value):
        if value.device.type == 'meta':
            raise RuntimeError('Conditioning produced a meta tensor without data. '
                               'Check model offload/residency execution-device configuration.')
        size = value.numel()*value.element_size()
        if identity in self.entries:
            return
        if value.device.type == 'cuda':
            import torch
            if (size <= self.gpu_budget-self.gpu_size and
                    torch.cuda.mem_get_info(value.device)[0] >= self.reserve):
                # The native caller does not mutate embeddings or VAE posterior
                # parameters. Keep their actual allocation on GPU, with no D2H.
                self.entries[identity] = (None, value.detach())
                self.gpu_size += size
                return
        if size > self.cpu_budget:
            return
        while self.entries and self.cpu_size+size > self.cpu_budget:
            _, (cpu, gpu) = self.entries.popitem(last=False)
            if cpu is not None: self.cpu_size -= cpu.numel()*cpu.element_size()
            if gpu is not None: self.gpu_size -= gpu.numel()*gpu.element_size()
        cpu = value.detach().to('cpu').contiguous().clone()
        if value.device.type == 'cuda': self.d2h_bytes += size
        self.entries[identity] = (cpu, None)
        self.cpu_size += size
        if value.device.type == 'cuda': self._admit_gpu(identity, value.detach())

    def clear(self):
        self.entries.clear()
        self.cpu_size = self.gpu_size = 0

    def snapshot(self):
        return {name: getattr(self, name) for name in ('hits', 'misses', 'cpu_size', 'gpu_size', 'h2d_bytes', 'd2h_bytes')}


class ConditioningCache:
    def __init__(self, pipeline, identity, *, directory=None, gpu_bytes=0, reserve_bytes=0,
                 ensure_encoder=None, event=None):
        self.pipeline, self.identity = pipeline, identity
        self.directory = Path(directory) / 'prompt-v1' if directory else None
        self.vae_directory = Path(directory) / 'vae-v1' if directory else None
        self.ensure_encoder, self.event = ensure_encoder, event
        # Mutable preprocessing buffers and immutable posterior/embedding tensors
        # share this allowance; do not independently spend the full VRAM budget.
        self.prepared_gpu_budget = gpu_bytes // 2
        self.prepared_cpu_budget = 64*1024**2
        self.store = TensorStore(192*1024**2, gpu_bytes-self.prepared_gpu_budget, reserve_bytes)
        self.disk_hits = self.disk_misses = self.vae_hits = self.dirty_frames = 0
        self.vae_disk_hits = self.vae_disk_misses = 0
        self._restores = []
        self._encode_keys = None
        self._encode_index = 0
        self._prepared = None
        self._prepared_keys = None
        self._last_inputs = None
        self._current_keys = None

    def _vae_context(self):
        vae = self.pipeline.vae
        return {'dtype': str(vae.dtype), 'config': dict(vae.config),
            'encode_options': {name: getattr(vae, name, None) for name in
                ('use_tiling', 'use_slicing', 'tile_sample_min_height', 'tile_sample_min_width',
                 'tile_sample_stride_height', 'tile_sample_stride_width')}}

    def _wrap(self, owner, name, factory):
        original = getattr(owner, name)
        self._restores.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, factory(original))

    def _device_context(self, device):
        """A posterior from a different numeric backend is not an exact hit."""
        import torch
        device = torch.device(device)
        context = {'device': device.type, 'torch': str(torch.__version__),
            'threads': torch.get_num_threads(),
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'float32_matmul_precision': torch.get_float32_matmul_precision()}
        if device.type == 'cuda':
            properties = torch.cuda.get_device_properties(device)
            context.update(name=properties.name, capability=[properties.major, properties.minor],
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic)
        else:
            context['cpu_capability'] = torch.backends.cpu.get_cpu_capability()
        return context

    def _load_vae(self, identity, value):
        import torch
        if self.vae_directory is None:
            return None
        path = self.vae_directory / (identity + '.safetensors')
        self.vae_disk_misses += 1
        if not path.is_file():
            return None
        try:
            from safetensors import safe_open
            from safetensors.torch import load_file
            if path.stat().st_size > 64*1024**2 + 4096:
                raise ValueError('Oversize VAE cache')
            spatial = self.pipeline.vae_scale_factor_spatial
            temporal = self.pipeline.vae_scale_factor_temporal
            expected_shape = [value.shape[0], self.pipeline.vae.config.z_dim*2,
                (value.shape[2]-1)//temporal+1, value.shape[3]//spatial, value.shape[4]//spatial]
            with safe_open(str(path), framework='pt', device='cpu') as file:
                metadata = file.metadata() or {}
                if (metadata.get('identity') != identity or list(file.keys()) != ['posterior'] or
                        file.get_slice('posterior').get_shape() != expected_shape):
                    raise ValueError('VAE cache identity/shape mismatch')
            saved = load_file(str(path), device='cpu')['posterior']
            if saved.dtype != self.pipeline.vae.dtype or not torch.isfinite(saved).all():
                raise ValueError('Invalid VAE posterior')
            checksum = hashlib.sha256(saved.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            if metadata.get('sha256') != checksum:
                raise ValueError('VAE cache checksum mismatch')
            self.store.put(identity, saved)
            result = self.store.get(identity, value.device, self.pipeline.vae.dtype)
            if result is not None:
                self.vae_disk_hits += 1
                self.vae_disk_misses -= 1
            return result
        except Exception as error:
            from safetensors import SafetensorError
            if not isinstance(error, (OSError, ValueError, KeyError, RuntimeError, SafetensorError)):
                raise
            return None

    def _save_vae(self, identity, parameters):
        if self.vae_directory is None or parameters.numel()*parameters.element_size() > 64*1024**2:
            return
        temporary = None
        try:
            import torch
            from safetensors.torch import save_file
            self.vae_directory.mkdir(parents=True, exist_ok=True)
            path = self.vae_directory / (identity + '.safetensors')
            temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
            entry = self.store.entries.get(identity)
            cpu = entry[0] if entry is not None else None
            if cpu is None:
                cpu = parameters.detach().to('cpu').contiguous()
                if parameters.device.type == 'cuda':
                    self.store.d2h_bytes += cpu.numel()*cpu.element_size()
            if not torch.isfinite(cpu).all():
                return
            checksum = hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
            save_file({'posterior': cpu}, str(temporary), metadata={'identity': identity, 'sha256': checksum})
            os.replace(temporary, path)
            entries = sorted(self.vae_directory.glob('*.safetensors'), key=lambda item: item.stat().st_mtime_ns)
            total = sum(item.stat().st_size for item in entries)
            for old in entries:
                if total <= 1024**3:
                    break
                if old != path:
                    total -= old.stat().st_size
                    old.unlink(missing_ok=True)
        except OSError:
            pass
        finally:
            if temporary is not None:
                try: temporary.unlink(missing_ok=True)
                except OSError: pass

    def install(self):
        self._wrap(self.pipeline, '_get_t5_prompt_embeds', self._prompt_wrapper)
        self._wrap(self.pipeline, 'preprocess_conditions', self._preprocess_wrapper)
        self._wrap(self.pipeline, 'prepare_video_latents', self._latents_wrapper)
        self._wrap(self.pipeline.vae, 'encode', self._vae_wrapper)
        return self

    def _prompt_wrapper(self, original):
        @wraps(original)
        def cached(prompt=None, num_videos_per_prompt=1, max_sequence_length=226, device=None, dtype=None):
            import torch
            target = device or self.pipeline._execution_device
            if torch.device(target).type == 'meta':
                raise RuntimeError('Prompt embeddings require a real CPU/CUDA execution device; got meta. '
                                   'Check model offload/residency execution-device configuration.')
            # LowMemoryWanVACEPipeline explicitly returns transformer precision;
            # the official WanVACE implementation defaults to text encoder dtype.
            low_memory = any(cls.__name__ == 'LowMemoryWanVACEPipeline' for cls in type(self.pipeline).__mro__)
            if dtype is None and not low_memory and self.pipeline.text_encoder is None and self.ensure_encoder:
                self.ensure_encoder()
            result_dtype = self.pipeline.transformer.dtype if low_memory else (dtype or self.pipeline.text_encoder.dtype)
            identity = key([self.identity, 'prompt', prompt, num_videos_per_prompt, max_sequence_length,
                            str(result_dtype), type(self.pipeline).__name__])
            value = self.store.get(identity, target, result_dtype)
            path = self.directory / (identity + '.safetensors') if self.directory else None
            if value is None and path is not None and path.is_file():
                # Bound corrupt/untrusted local cache reads. Expected batch=1, UMT5 dimension=4096.
                try:
                    if path.stat().st_size > 16*1024**2: raise ValueError('Oversize prompt cache')
                    from safetensors.torch import load_file
                    from safetensors import safe_open
                    with safe_open(str(path), framework='pt', device='cpu') as saved_file:
                        metadata = saved_file.metadata() or {}
                    if metadata.get('identity') != identity: raise ValueError('Prompt cache identity mismatch')
                    saved = load_file(str(path), device='cpu')['embedding']
                    if (saved.ndim != 3 or saved.shape[0] != 1 or saved.shape[1] != max_sequence_length
                            or saved.shape[2] != 4096 or saved.dtype != result_dtype
                            or not torch.isfinite(saved).all()): raise ValueError('Invalid prompt cache')
                    checksum = hashlib.sha256(saved.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    if metadata.get('sha256') != checksum: raise ValueError('Prompt cache checksum mismatch')
                    self.store.put(identity, saved)
                    value = self.store.get(identity, target, result_dtype)
                    self.disk_hits += 1
                except Exception as error:
                    # A cache failure falls back to actual encoding, never to fabricated data.
                    # safetensors uses its own extension exception rather than
                    # ValueError for malformed headers. Never swallow cancellation.
                    from safetensors import SafetensorError
                    if not isinstance(error, (OSError, ValueError, KeyError, RuntimeError, SafetensorError)):
                        raise
                    value = None
            if value is not None: return value
            self.disk_misses += 1
            if self.ensure_encoder: self.ensure_encoder()
            value = original(prompt, num_videos_per_prompt, max_sequence_length, device, dtype)
            self.store.put(identity, value)
            if path is not None:
                from safetensors.torch import save_file
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
                try:
                    cpu = self.store.entries.get(identity)
                    if cpu:
                        embedding = cpu[0]
                        if embedding is None:
                            embedding = cpu[1].detach().to('cpu').contiguous()
                            self.store.d2h_bytes += embedding.numel()*embedding.element_size()
                        checksum = hashlib.sha256(embedding.view(torch.uint8).numpy().tobytes()).hexdigest()
                        save_file({'embedding': embedding}, str(temporary), metadata={'identity': identity, 'sha256': checksum})
                    if temporary.exists(): os.replace(temporary, path)
                    # A finite 512 MiB disk budget, oldest cache entries removed first.
                    entries = sorted(path.parent.glob('*.safetensors'), key=lambda p: p.stat().st_mtime_ns)
                    total = sum(p.stat().st_size for p in entries)
                    for old in entries:
                        if total <= 512*1024**2: break
                        if old != path:
                            total -= old.stat().st_size
                            old.unlink(missing_ok=True)
                except OSError:
                    # Read-only/full cache storage must not turn valid inference
                    # into a failed generation. The in-memory result remains valid.
                    pass
                finally:
                    try: temporary.unlink(missing_ok=True)
                    except OSError: pass
            return value
        return cached

    def _preprocess_wrapper(self, original):
        @wraps(original)
        def prepared(video=None, mask=None, reference_images=None, batch_size=1, height=480, width=832,
                     num_frames=81, dtype=None, device=None):
            import torch
            from PIL import Image
            # The adapter supplies PIL lists. Other native input forms must retain
            # native validation and cannot inherit keys from an earlier PIL call.
            if (video is not None and (not isinstance(video, (list, tuple)) or
                    not video or not all(isinstance(i, Image.Image) for i in video))) or (
                    mask is not None and (not isinstance(mask, (list, tuple)) or
                    not mask or not all(isinstance(i, Image.Image) for i in mask))):
                self._current_keys = self._last_inputs = None
                return original(video, mask, reference_images, batch_size, height, width, num_frames, dtype, device)
            videos = tuple(image_key(i) for i in video) if video is not None else None
            masks = tuple(image_key(i) for i in mask) if mask is not None else None
            if reference_images is None:
                refs = [[]]
            elif isinstance(reference_images, Image.Image):
                refs = [[reference_images]]
            elif isinstance(reference_images, (tuple, list)) and reference_images and all(isinstance(i, Image.Image) for i in reference_images):
                refs = [reference_images]
            elif (isinstance(reference_images, (tuple, list)) and reference_images and
                    all(isinstance(batch, list) and batch and all(isinstance(i, Image.Image) for i in batch)
                        for batch in reference_images)):
                refs = reference_images
            else:
                self._current_keys = self._last_inputs = None
                return original(video, mask, reference_images, batch_size, height, width, num_frames, dtype, device)
            ref_keys = tuple(tuple(image_key(i) for i in batch) for batch in refs)
            context = (batch_size, height, width, num_frames, str(dtype), str(device),
                key(dict(self.pipeline.video_processor.config)), self.pipeline.vae_scale_factor_spatial,
                tuple(self.pipeline.transformer.config.patch_size))
            current = (context, videos, masks, ref_keys)
            old = self._prepared_keys
            if self._prepared is not None and current == old:
                self._current_keys, self._last_inputs = current, self._prepared
                return self._prepared
            # Patch only dirty frames in the owned input buffers. This is preprocessing,
            # NOT a promise that globally coupled denoising can patch final pixels.
            can_patch = (old is not None and old[0] == context and videos is not None and old[1] is not None
                         and len(videos) == len(old[1]) and ref_keys == old[3]
                         and (masks is None) == (old[2] is None)
                         and (masks is None or len(masks) == len(old[2])))
            if (can_patch and batch_size == 1 and all(i.size == (width, height) for i in video)
                    and (mask is None or all(i.size == (width, height) for i in mask))):
                prepared_video, prepared_mask, prepared_refs = self._prepared
                dirty_video = [i for i, (a, b) in enumerate(zip(videos, old[1])) if a != b]
                dirty_mask = [i for i, (a, b) in enumerate(zip(masks or (), old[2] or ())) if a != b]
                for dirty, images, destination, is_mask in (
                        (dirty_video, video, prepared_video, False), (dirty_mask, mask, prepared_mask, True)):
                    if not dirty: continue
                    changed = self.pipeline.video_processor.preprocess_video([images[i] for i in dirty], height, width)
                    if is_mask: changed = torch.clamp((changed+1)/2, min=0, max=1)
                    changed = changed.to(device=destination.device, dtype=destination.dtype)
                    destination.index_copy_(2, torch.tensor(dirty, device=destination.device), changed)
                    self.dirty_frames += len(dirty)
                self._prepared_keys = current
                self._current_keys, self._last_inputs = current, self._prepared
                return self._prepared
            result = original(video=video, mask=mask, reference_images=reference_images, batch_size=batch_size,
                              height=height, width=width, num_frames=num_frames, dtype=dtype, device=device)
            tensors = list(result[:2]) + [t for batch in result[2] for t in batch]
            cpu_size = sum(t.numel()*t.element_size() for t in tensors if t.device.type == 'cpu')
            gpu_size = sum(t.numel()*t.element_size() for t in tensors if t.device.type == 'cuda')
            # Reserve only a fraction of the cache for mutable preprocessing buffers.
            if cpu_size <= self.prepared_cpu_budget and gpu_size <= self.prepared_gpu_budget:
                self._prepared, self._prepared_keys = result, current
            else: self._prepared = self._prepared_keys = None
            self._current_keys = current
            self._last_inputs = result
            return result
        return prepared

    def _latents_wrapper(self, original):
        @wraps(original)
        def cached(video, mask, reference_images=None, generator=None, device=None):
            current = self._current_keys
            # Only our inspected preprocessing call establishes valid semantic keys.
            if (current is None or self._last_inputs is None or video is not self._last_inputs[0]
                    or mask is not self._last_inputs[1] or reference_images is not self._last_inputs[2]):
                return original(video, mask, reference_images, generator, device)
            context, videos, masks, refs = current
            vae_context = self._vae_context()
            self._encode_keys = ([key([self.identity, 'vae', context, vae_context, videos, masks, 'inactive']),
                                  key([self.identity, 'vae', context, vae_context, videos, masks, 'reactive'])] if mask is not None else
                                 [key([self.identity, 'vae', context, vae_context, videos, 'video'])])
            # The native absent mask is an all-one tensor; the inactive input is
            # exactly zero regardless of the source/control. Zero source with no
            # image video also makes both branches identical. No GPU readback.
            zero_identity = key([self.identity, 'vae_zero', context, vae_context])
            if videos is None:
                self._encode_keys = [zero_identity for _ in self._encode_keys]
            elif masks is None and mask is not None:
                self._encode_keys[0] = zero_identity
            self._encode_keys += [key([self.identity, 'vae_reference', context[:3], vae_context, ref])
                                 for batch in refs for ref in batch if ref]
            self._encode_index = 0
            try: return original(video, mask, reference_images, generator, device)
            finally: self._encode_keys = None
        return cached

    def _vae_wrapper(self, original):
        @wraps(original)
        def cached(value, return_dict=True):
            identity = None
            if self._encode_keys is not None and self._encode_index < len(self._encode_keys):
                identity = self._encode_keys[self._encode_index]
                self._encode_index += 1
            # The reference canvas size can depend on the source aspect ratio even
            # when requested width/height stay unchanged. Shape/precision are part
            # of the semantic key; reading GPU bytes back merely to hash is avoided.
            if identity:
                identity = key([identity, list(value.shape), str(value.dtype), str(self.pipeline.vae.dtype),
                    self._device_context(value.device)])
            saved = self.store.get(identity, value.device, self.pipeline.vae.dtype) if identity else None
            if identity and saved is None:
                saved = self._load_vae(identity, value)
            if saved is not None:
                from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
                from diffusers.models.modeling_outputs import AutoencoderKLOutput
                self.pipeline.vae.clear_cache()
                posterior = DiagonalGaussianDistribution(saved)
                self.vae_hits += 1
                return AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)
            result = original(value, return_dict=return_dict)
            if identity:
                posterior = result.latent_dist if return_dict else result[0]
                self.store.put(identity, posterior.parameters)
                self._save_vae(identity, posterior.parameters)
            return result
        return cached

    def snapshot(self):
        return dict(self.store.snapshot(), disk_hits=self.disk_hits, disk_misses=self.disk_misses,
                    vae_hits=self.vae_hits, dirty_frames=self.dirty_frames,
                    vae_disk_hits=self.vae_disk_hits, vae_disk_misses=self.vae_disk_misses)

    def clear_request(self):
        """Forget user conditioning while retaining installed model wrappers."""
        self.store.clear()
        self.store.hits = self.store.misses = self.store.h2d_bytes = self.store.d2h_bytes = 0
        self._prepared = self._prepared_keys = None
        self._last_inputs = self._encode_keys = self._current_keys = None
        self._encode_index = 0
        self.disk_hits = self.disk_misses = self.vae_hits = self.dirty_frames = 0
        self.vae_disk_hits = self.vae_disk_misses = 0

    def close(self):
        for owner, name, overridden, previous in reversed(self._restores):
            if overridden: setattr(owner, name, previous)
            else: delattr(owner, name)
        self._restores.clear()
        self.clear_request()

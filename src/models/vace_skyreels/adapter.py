"""Local Diffusers bridge. Small-GPU smoke tests: docs/vram-validation.md.

No downloader, fake output, custom multibranch transformer or silent model fallback.
"""
from dataclasses import dataclass
from pathlib import Path
import math
from core.model_adapter import (Capabilities, Frame, GenerationRequest, GenerationResult,
                                ProgressCallback, UnsupportedControl, Video, VFXModelAdapter)

@dataclass(frozen=True)
class LocalModelFiles:
    checkpoint: Path
    components: Path  # Local Wan2.1-VACE-14B-Diffusers components; no base transformer weights needed.


class VaceSkyreelsAdapter(VFXModelAdapter):
    def __init__(self, files: LocalModelFiles, *, dtype: str = 'float16', cpu_offload: bool = True,
                 offload_mode: str = 'adaptive', device: int | str = 'auto', cache_dir=None):
        if dtype not in ('bfloat16', 'float16', 'float32'):
            raise ValueError('Unsupported compute dtype')
        self.files, self.dtype, self.cpu_offload = files, dtype, cpu_offload
        self._pipeline = None
        if offload_mode not in ('adaptive', 'sequential', 'model', 'none'): raise ValueError('Invalid offload mode')
        self.offload_mode = offload_mode if cpu_offload else 'none'
        if device != 'auto' and (type(device) is not int or device < 0): raise ValueError('Invalid CUDA device')
        self.device, self.cache_dir = device, cache_dir
        self._workload = self._memory_plan = self._weight_cache = self._conditioning_cache = None
        self._operation = 'not_started'
        self._handles = []
        self._checkpoint_context = None
        self._parallel_attention = None

    def configure_workload(self, request):
        self.validate(request)
        self._workload = request

    def set_checkpoint_context(self, context):
        """The engine supplies the current chunk identity and recovery directory."""
        self._checkpoint_context = dict(context) if context is not None else None

    def _event(self, stage, **values):
        callback = getattr(self, '_event_callback', None)
        if callback: callback({'type': 'stage', 'stage': stage, **values})

    def capabilities(self):
        return Capabilities('vace_skyreels', frozenset({'depth', 'edges', 'scribble', 'pose', 'flow', 'grayscale'}),
                            1, False, 'Local FP16 smoke test passed; control quality and larger workloads UNKNOWN')

    def load(self):
        if self._pipeline is not None:
            return
        if not self.files.checkpoint.is_file():
            raise FileNotFoundError(f'Local merge checkpoint missing: {self.files.checkpoint}. No download attempted.')
        required = ['model_index.json', 'transformer/config.json', 'vae/config.json',
                    'text_encoder/config.json', 'tokenizer/tokenizer_config.json', 'scheduler/scheduler_config.json']
        for relative in required:
            if not (self.files.components / relative).is_file():
                raise FileNotFoundError(f'Local component missing: {relative}. No download attempted.')
        from .checkpoint import inspect_header
        metadata = inspect_header(self.files.checkpoint)
        import torch
        # Set once before native CPU work; numerical kernels can use every allowed core.
        import os
        from .parallel_attention import environment_settings, cuda_group_configuration
        parallel = environment_settings(os.environ)
        if parallel is not None:
            if self.device not in ('auto', 0):
                raise ValueError('Parallel attention requires the reserved primary CUDA device 0')
            cuda_group_configuration(*parallel)
            # The server maps the leader to local index 0. Choosing the GPU
            # with most free memory could otherwise put weights on a peer.
            self.device = 0
        threads = os.environ.get('VFX_CPU_THREADS')
        if threads is not None:
            torch.set_num_threads(int(threads))
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
            self._event('Потоки CPU настроены', cpu_threads=torch.get_num_threads(),
                        cpu_interop_threads=torch.get_num_interop_threads())
        from diffusers import AutoencoderKLWan, WanVACEPipeline, WanVACETransformer3DModel
        from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
        from accelerate import init_empty_weights
        import json
        config = json.loads((self.files.components / 'transformer/config.json').read_text(encoding='utf-8'))
        with init_empty_weights():
            skeleton = WanVACETransformer3DModel.from_config(config)
        expected = {key: list(value.shape) for key, value in skeleton.named_parameters()}
        # For this inspected Wan layout, the official converter performs key renaming only.
        mapped = convert_wan_transformer_to_diffusers(dict(metadata['shapes']))
        if mapped != expected:
            raise ValueError('Checkpoint keys/shapes differ from the local VACE configuration. Refusing partial loading.')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU unavailable. This adapter has no validated CPU inference configuration.')
        if self.device == 'auto':
            self.device = max(range(torch.cuda.device_count()),key=lambda index:torch.cuda.mem_get_info(index)[0])
        if self.device >= torch.cuda.device_count(): raise ValueError('Configured CUDA device unavailable')
        torch.cuda.set_device(self.device)
        if self.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported(including_emulation=False):
            self.dtype = 'float16'
            self._event('GPU не поддерживает BF16 аппаратно; используется FP16')
        dtype = getattr(torch, self.dtype)
        transformer = skeleton.to(dtype=dtype)
        for name, module in transformer.named_modules():
            if any(part in name.split('.') for part in transformer._keep_in_fp32_modules):
                module.to(dtype=torch.float32)
        for name, parameter in transformer.named_parameters():
            if 'scale_shift_table' in name:
                parameter.data = parameter.data.to(dtype=torch.float32)
        # Model CPU offload moves the entire transformer at once. Its parameter bytes
        # are a strict lower bound, NOT an estimated complete inference requirement.
        parameter_bytes = sum(p.numel()*p.element_size() for p in transformer.parameters())
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        if self.offload_mode in ('model', 'none') and free_bytes < parameter_bytes:
            raise RuntimeError(f'Недостаточно свободной VRAM для текущего режима загрузки: только параметры '
                f'трансформера требуют {parameter_bytes/1024**3:.1f} ГиБ, свободно {free_bytes/1024**3:.1f} ГиБ. '
                'Включите «Разгрузка GPU на CPU» в параметрах или используйте GPU с большей памятью. '
                'FP8-файл в этом адаптере преобразуется в выбранный dtype и не уменьшает эту границу.')
        from .memory_manager import choose_memory_plan, GIB
        import psutil
        ram_limit = int(os.environ.get('VFX_RAM_LIMIT_BYTES', '0'))
        remaining_ram = psutil.virtual_memory().available
        if ram_limit:
            remaining_ram = min(remaining_ram, max(0, ram_limit-psutil.Process().memory_info().rss))
        # File sizes are conservative component parameter bounds for this local
        # BF16 text / FP32 VAE layout; remeasure loaded VAE below.
        vae_bytes = (self.files.components / 'vae/diffusion_pytorch_model.safetensors').stat().st_size
        text_bytes = sum(p.stat().st_size for p in (self.files.components / 'text_encoder').glob('*.safetensors'))
        text_cpu_bytes = text_bytes
        gpu_encoder_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
        if gpu_encoder_dtype == torch.float32: text_bytes *= 2
        largest = max(p.numel()*p.element_size() for p in transformer.parameters())
        reserve = max(2*GIB, total_bytes//4)
        if self._workload:
            r = self._workload
            tokens = (r.width//16)*(r.height//16)*((r.frame_count-1)//4+1+len(r.references))
            # Admission headroom only, not a claimed measured activation peak.
            reserve = max(reserve, tokens*config['num_attention_heads']*config['attention_head_dim']*
                          torch.empty((), dtype=dtype).element_size()*64)
        conditioning_budget = min(4*GIB, max(0, free_bytes-reserve)//8)
        self._memory_plan = choose_memory_plan(free_vram_bytes=max(0,free_bytes-conditioning_budget), total_vram_bytes=total_bytes,
            transformer_bytes=parameter_bytes, vae_bytes=vae_bytes, text_encoder_bytes=text_bytes,
            available_ram_bytes=max(0, remaining_ram-text_cpu_bytes-vae_bytes-256*1024**2), ram_limit_bytes=ram_limit,
            largest_layer_bytes=largest, mode=self.offload_mode, device=f'cuda:{self.device}',
            activation_reserve_bytes=reserve)
        # Explicit choices are kept in offload_mode for saved-request compatibility.
        selected_mode = self._memory_plan.mode
        self._event('План памяти рассчитан для задачи', memory_plan=self._memory_plan.as_dict(),
                    gpu_name=torch.cuda.get_device_name(self.device))
        # The official converter above verifies every name/shape. Install the
        # resulting immutable mapping one parameter at a time: no full 35GB RAM
        # state dict is needed even when a powerful GPU can hold the transformer.
        self._event('Подготовка трансформера', component='transformer', offload=selected_mode)
        from .streamed_weights import StreamedSafetensors
        weights = StreamedSafetensors(self.files.checkpoint, convert_wan_transformer_to_diffusers)
        if selected_mode != 'sequential':
            from .memory_manager import load_resident_weights
            self._event('Прямая загрузка параметров в VRAM', component='transformer')
            load_resident_weights(transformer, weights, f'cuda:{self.device}')
        self._event('Загрузка VAE на CPU', component='vae')
        vae = AutoencoderKLWan.from_pretrained(str(self.files.components), subfolder='vae',
                                              local_files_only=True, torch_dtype=torch.float32)
        if selected_mode in ('sequential','model'):
            from .low_memory import LowMemoryWanVACEPipeline, install_offload
            from transformers import UMT5EncoderModel
            pipeline = LowMemoryWanVACEPipeline.from_pretrained(str(self.files.components),
                transformer=transformer, vae=vae, text_encoder=None, local_files_only=True, torch_dtype=dtype)
            pipeline._vfx_execution_device = torch.device(f'cuda:{self.device}')
            def ensure_encoder():
                if pipeline.text_encoder is None:
                    self._operation = 'text_encoder.loading'
                    self._event('Загрузка UMT5 на CPU (BF16)', component='text_encoder')
                    pipeline.text_encoder = UMT5EncoderModel.from_pretrained(str(self.files.components / 'text_encoder'),
                        local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
                    pipeline.text_encoder.requires_grad_(False)
                    def begin_encoder(module,args):
                        self._operation = 'text_encoder.forward'
                        self._event('Вычисления: text_encoder', component='text_encoder')
                    def end_encoder(module,args,result):
                        self._event('Завершено: text_encoder', component='text_encoder')
                    self._handles.extend([pipeline.text_encoder.register_forward_pre_hook(begin_encoder),
                                          pipeline.text_encoder.register_forward_hook(end_encoder)])
            if selected_mode == 'sequential':
                self._weight_cache = install_offload(pipeline, weights, self._event, plan=self._memory_plan)
            else:
                # Hybrid residency: text on CPU, transformer and VAE stay on GPU
                # across windows. Native model_cpu_offload would unnecessarily
                # move the entire transformer to RAM before every VAE decode.
                pipeline.vae.to(f'cuda:{self.device}')
                pipeline.vae.enable_tiling(tile_sample_min_height=128,tile_sample_min_width=128,
                    tile_sample_stride_height=96,tile_sample_stride_width=96)
                pipeline.vae.enable_slicing()
                self._event('Трансформер и VAE остаются в VRAM; UMT5 на CPU', component='transformer')
        else:
            from transformers import UMT5EncoderModel
            # Preserve UMT5's trained BF16 range; FP16 can overflow its embeddings.
            encoder = UMT5EncoderModel.from_pretrained(str(self.files.components / 'text_encoder'),
                local_files_only=True, torch_dtype=gpu_encoder_dtype, low_cpu_mem_usage=True)
            pipeline = WanVACEPipeline.from_pretrained(str(self.files.components), transformer=transformer,
                vae=vae, text_encoder=encoder, local_files_only=True, torch_dtype=dtype)
            pipeline.vae.enable_tiling()
            pipeline.vae.enable_slicing()
            ensure_encoder = None
        if selected_mode == 'none':
            pipeline.to(f'cuda:{self.device}')
        for model in (pipeline.transformer, pipeline.vae, pipeline.text_encoder):
            if model is not None: model.eval(); model.requires_grad_(False)
        from .conditioning_cache import ConditioningCache, identity_for_components
        # Separate small conditioning admission from the large weight cache.
        self._conditioning_cache = ConditioningCache(pipeline,
            identity_for_components(self.files.components, self.files.checkpoint, self.dtype),
            directory=self.cache_dir or os.environ.get('VFX_CACHE_DIR'), gpu_bytes=conditioning_budget,
            reserve_bytes=reserve, ensure_encoder=ensure_encoder, event=self._event).install()
        self._pipeline = pipeline
        if parallel is not None:
            from .parallel_attention import install_parallel_attention
            self._parallel_attention = install_parallel_attention(pipeline.transformer,
                parallel[0], min_tokens=parallel[1], event=self._event)
        for component in ('text_encoder', 'vae', 'transformer'):
            model = getattr(pipeline, component)
            if model is None: continue
            for name, module in model.named_modules():
                label = component + ('.'+name if name else '')
                def before(module, args, label=label):
                    self._operation = label
                    if label.startswith(('transformer.blocks.', 'transformer.vace_blocks.')) and label.count('.') == 2:
                        self._event('Вычисления: '+label, component=label)
                self._handles.append(module.register_forward_pre_hook(before))
            if component != 'vae':
                def start(module, args, component=component): self._event('Вычисления: '+component, component=component)
                def end(module, args, output, component=component): self._event('Завершено: '+component, component=component)
                self._handles.extend([model.register_forward_pre_hook(start), model.register_forward_hook(end)])
        self._event('Модель загружена; готова к inference')

    def reset_request_state(self):
        """Retain immutable model weights for the next isolated worker job."""
        if self._parallel_attention is not None:
            self._parallel_attention.flush()
        self._workload = self._checkpoint_context = None
        self._operation = 'idle'
        if self._conditioning_cache is not None:
            self._conditioning_cache.clear_request()
        pipeline = self._pipeline
        if pipeline is not None:
            pipeline.vae.clear_cache()
            # UniPC retains denoising tensors; a fresh scheduler from the same
            # immutable config also isolates future scheduler implementations.
            pipeline.scheduler = type(pipeline.scheduler).from_config(pipeline.scheduler.config)
            pipeline._attention_kwargs = pipeline._current_timestep = None
            pipeline._interrupt = False
            pipeline._num_timesteps = 0
            pipeline._guidance_scale = 1.0

    def unload(self):
        if self._parallel_attention is not None:
            handle, self._parallel_attention = self._parallel_attention, None
            handle.close()
        for handle in self._handles: handle.remove()
        self._handles.clear()
        if self._conditioning_cache is not None:
            self._conditioning_cache.close(); self._conditioning_cache = None
        if self._weight_cache is not None:
            self._weight_cache.close(); self._weight_cache = None
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            # Drop all owned references; allocator cleanup is best effort, not a VRAM guarantee.
            del pipeline
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def validate(self, request):
        r = request
        if not r.prompt.strip():
            raise ValueError('Опишите желаемую сцену.')
        if r.width <= 0 or r.height <= 0 or r.width % 16 or r.height % 16:
            raise ValueError(f'Размер {r.width} × {r.height} не подходит модели. '
                'Ширина и высота должны быть кратны 16; вызывайте адаптер через движок для автоматического выравнивания.')
        if r.frame_count < 1 or (r.frame_count - 1) % 4:
            raise ValueError('VACE frame count must be 4n+1')
        if r.steps < 1 or not 0 <= r.seed < 2**63 or not math.isfinite(r.guidance) or r.guidance < 1:
            raise ValueError('Invalid steps, seed or guidance')
        if not math.isfinite(r.fps) or r.fps <= 0:
            raise ValueError('FPS must be finite and positive')
        if len(r.controls) > 1 or (r.controls and r.source is not None):
            raise UnsupportedControl('Native VACE exposes one video conditioning stream. Simultaneous source/depth/edges is UNKNOWN.')
        if any(c.kind not in self.capabilities().controls for c in r.controls):
            raise UnsupportedControl('Control not supported by this adapter')
        if r.generation_mask is not None and r.source is None:
            raise UnsupportedControl('This adapter supports generation masks only with a source video')
        videos = [(r.source, 'RGB'), (r.generation_mask, 'L')] + [(c.video, 'RGB') for c in r.controls]
        for video, mode in videos:
            if video is None:
                continue
            if len(video.frames) != r.frame_count or not math.isclose(video.fps, r.fps):
                raise ValueError('Engine must synchronize frame count and FPS before inference')
            if any((f.width, f.height, f.mode) != (r.width, r.height, mode) for f in video.frames):
                raise ValueError('Engine must align dimensions and color format before inference')
        if any(f.mode != 'RGB' for f in r.references):
            raise ValueError('Reference images must be RGB')
        indices = set()
        for anchor in r.anchors:
            if anchor.index in indices or not 0 <= anchor.index < r.frame_count or anchor.image.mode!='RGB':
                raise ValueError('Invalid temporal frame anchor')
            indices.add(anchor.index)

    def generate(self, request, progress=None):
        self.validate(request)
        if self._pipeline is None:
            raise RuntimeError('Model not loaded. Call load() with local files first.')
        import torch
        if self._parallel_attention is not None:
            self._parallel_attention.begin_request()
        from contextlib import nullcontext
        from .conditioning import prepare_inputs
        r = request
        video,mask,references = prepare_inputs(r)
        session = None
        generator = torch.Generator('cpu').manual_seed(r.seed)
        if self._checkpoint_context is not None:
            from .step_checkpoint import StepCheckpointSession, StepCheckpointError
            if self._checkpoint_context.get('seed') != r.seed:
                raise StepCheckpointError('Engine checkpoint seed differs from the generation request')
            count = len(r.references)
            shape = (1, self._pipeline.transformer.config.in_channels,
                     (r.frame_count - 1) // self._pipeline.vae_scale_factor_temporal + 1 + count,
                     r.height // self._pipeline.vae_scale_factor_spatial,
                     r.width // self._pipeline.vae_scale_factor_spatial)
            session = StepCheckpointSession(self._pipeline, self._checkpoint_context, r.steps, shape)
            generator = session.generator
            if not session.supported:
                self._event('Продолжение по шагам UNKNOWN; доступны завершённые чанки', reason=session.reason)
            elif session.start_step:
                self._event('Продолжение denoising с сохранённого шага', completed_steps=session.start_step,
                            total_steps=r.steps, chunk=self._checkpoint_context['chunk'])
                if progress is not None:
                    progress(session.start_step, r.steps)
        def on_step(pipeline, step, timestep, kwargs):
            if not torch.isfinite(kwargs['latents']).all():
                raise RuntimeError(f'Non-finite denoising latents at step {step+1}; refusing invalid output')
            completed = (session.start_step if session else 0) + step + 1
            if session is not None:
                session.record(completed, timestep, kwargs['latents'])
            if progress is not None:
                progress(completed, r.steps)
            return kwargs
        from .profiling import NativeProfiler
        import os
        from core.input_dependencies import frame_fingerprint, video_fingerprint, content_key
        input_identity = content_key({'source':video_fingerprint(r.source),
            'mask':video_fingerprint(r.generation_mask),
            'controls':[(c.kind,video_fingerprint(c.video)) for c in r.controls],
            'references':[frame_fingerprint(f) for f in r.references],
            'anchors':[(a.index,frame_fingerprint(a.image)) for a in r.anchors]})
        profiler = NativeProfiler({'backend': 'vace_skyreels', 'prompt': r.prompt, 'negative_prompt': r.negative_prompt,
            'width': r.width, 'height': r.height, 'frames': r.frame_count, 'steps': r.steps, 'seed': r.seed,
            'guidance': r.guidance, 'dtype': self.dtype, 'inputs':input_identity,
            'model':self._conditioning_cache.identity if self._conditioning_cache else None},
            event=getattr(self, '_event_callback', None),
            cuda_events=os.environ.get('VFX_CUDA_EVENT_TIMING') == '1',
            trace_path=os.environ.get('VFX_TRACE_PATH'))
        profiler.annotate('memory_plan', self._memory_plan.as_dict() if self._memory_plan else None)
        profiler.annotate('gpu', {'name':torch.cuda.get_device_name(self.device),
            'capability':list(torch.cuda.get_device_capability(self.device)),
            'bf16_native':torch.cuda.is_bf16_supported(including_emulation=False)})
        weights_before = self._weight_cache.snapshot() if self._weight_cache else {}
        with torch.inference_mode(), session if session is not None else nullcontext(), profiler:
            profiler.install(self._pipeline)
            try:
                self._event('Inference: кодирование, denoising и декодирование')
                result = self._pipeline(prompt=r.prompt, negative_prompt=r.negative_prompt, video=video, mask=mask,
                    reference_images=references, height=r.height, width=r.width, num_frames=r.frame_count,
                    num_inference_steps=r.steps, guidance_scale=r.guidance, conditioning_scale=1.0,
                    generator=generator, latents=session.latents if session else None, output_type='pil',
                    callback_on_step_end=on_step, num_videos_per_prompt=1)
                if self._weight_cache:
                    stats = self._weight_cache.snapshot()
                    profiler.record_transfer('cpu_to_cuda', stats['h2d_bytes']-weights_before.get('h2d_bytes',0), kind='weights')
                    profiler.recorder.annotate('weight_cache_total', stats)
                    profiler.recorder.annotate('weight_cache_window', {k: stats[k]-weights_before[k] for k in
                        ('requests','ram_hits','gpu_hits','source_reads','source_bytes','h2d_bytes','h2d_avoided_bytes')})
                if self._conditioning_cache:
                    profiler.recorder.annotate('conditioning_cache', self._conditioning_cache.snapshot())
                profiler.recorder.annotate('memory_plan', self._memory_plan.as_dict() if self._memory_plan else None)
                if self._parallel_attention is not None:
                    stats = self._parallel_attention.snapshot()
                    profiler.annotate('parallel_attention', stats)
                    profiler.record_transfer('cuda_to_cuda', stats['peer_bytes'], kind='attention_heads')
            except Exception as error:
                if self._parallel_attention is not None:
                    try:
                        stats = self._parallel_attention.snapshot()
                        profiler.annotate('parallel_attention', stats)
                        profiler.record_transfer('cuda_to_cuda', stats['peer_bytes'], kind='attention_heads')
                    except Exception as cleanup_error:
                        error.add_note('Parallel attention flush/metrics failed: '+str(cleanup_error))
                profiler.annotate('failed_operation', self._operation)
                self._event('Ошибка inference', operation=self._operation,
                    peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
                raise
        output = tuple(Frame(im.width, im.height, im.convert('RGB').tobytes()) for im in result.frames[0])
        if len(output) != r.frame_count:
            raise RuntimeError('Unexpected output frame count from backend')
        return GenerationResult(Video(output, r.fps), self.capabilities().backend_id, r.seed)

"""Native VideoX-Fun execution, with request-local structural conditioning.

Uses upstream public H3 encoders, packed-reference pipeline and control transformer.
No ComfyUI modules, server, nodes or workflow executor are imported.
The combination of reference rows and structural controls needs full-weight
regression renders before it can be advertised as reproducing an author's shot.
"""
from pathlib import Path


def load_pipeline(config, cpu_offload, dtype_name, stage=lambda text: None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Для нативного H3 нужен CUDA runtime. Запустите install_h3_runtime.ps1.')
    from videox_fun.models import (AutoencoderKLMiniMaxH3,AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3ControlTransformer3DModel,Qwen2TokenizerFast,Qwen3VLForConditionalGeneration,Qwen3VLProcessor)
    from videox_fun.pipeline import MiniMaxH3ControlPipeline
    from videox_fun.utils import MiniMaxH3Scheduler,apply_gpu_memory_mode
    from safetensors.torch import load_file
    dtype = getattr(torch,dtype_name)
    if dtype_name == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Этот GPU не поддерживает BF16. Выберите FP16 для H3.')
    root = str(Path(config['model_dir']).resolve())
    stage('H3 · загрузка Ref2VA transformer')
    transformer = MiniMaxH3ControlTransformer3DModel.from_pretrained(
        root,subfolder='transformer_ref',low_cpu_mem_usage=True,torch_dtype=dtype,
        local_files_only=True,control_blocks_places=list(range(0,50,5)),
        control_in_dim=49,control_apply_audio=False,inpaint_masked_pixel_mode='post_norm')
    stage('H3 · загрузка Fun ControlNet Union 2.0')
    state = load_file(config['control_checkpoint'],device='cpu')
    expected = {key for key in transformer.state_dict() if key.startswith(('control_','control_blocks.'))}
    if not expected or not expected.issubset(state):
        raise RuntimeError('ControlNet не соответствует нативной Union 2.0. Comfy-кванты сюда не подходят.')
    missing,unexpected = transformer.load_state_dict(state,strict=False)
    if unexpected:
        raise RuntimeError('Неизвестные ключи ControlNet: '+', '.join(unexpected[:5]))
    del state
    common = dict(low_cpu_mem_usage=True,torch_dtype=dtype,local_files_only=True)
    stage('H3 · загрузка video VAE')
    vae = AutoencoderKLMiniMaxH3.from_pretrained(root,subfolder='vae',**common)
    stage('H3 · загрузка audio VAE')
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(root,subfolder='audio_vae',**common)
    stage('H3 · загрузка обязательного энкодера текста и изображений')
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(str(Path(root)/'text_encoder'),**common).eval()
    pipeline = MiniMaxH3ControlPipeline(
        vae=vae,audio_vae=audio_vae,text_encoder=text_encoder,transformer=transformer,
        tokenizer=Qwen2TokenizerFast.from_pretrained(str(Path(root)/'tokenizer'),local_files_only=True),
        processor=Qwen3VLProcessor.from_pretrained(str(Path(root)/'processor'),local_files_only=True),
        scheduler=MiniMaxH3Scheduler.from_pretrained(root,subfolder='scheduler',local_files_only=True),
        audio_scheduler=MiniMaxH3Scheduler.from_pretrained(root,subfolder='audio_scheduler',local_files_only=True))
    if hasattr(vae,'enable_tiling'): vae.enable_tiling()
    mode = config.get('offload_mode','model_group_offload') if cpu_offload else 'model_full_load'
    if mode not in ('model_group_offload','model_cpu_offload','sequential_cpu_offload','model_full_load'):
        raise ValueError('Неизвестный режим памяти H3.')
    stage('H3 · настройка памяти: '+mode)
    apply_gpu_memory_mode(pipeline,mode,torch.device('cuda'),dtype,exclude_module_name=[],strict=True)
    return pipeline


def video_tensor(video, count, *, channels=3):
    import numpy as np
    import torch
    shape = (video.frames[0].height,video.frames[0].width,channels)
    frames = list(video.frames)
    frames += [frames[-1]]*max(0,count-len(frames))
    array = np.stack([np.frombuffer(frame.pixels,dtype=np.uint8).reshape(shape) for frame in frames[:count]])
    return torch.from_numpy(array.copy()).permute(3,0,1,2).unsqueeze(0).float()/255


def pad_control_rows(control_rows, video_row_count):
    """Reference rows precede generated video rows in the upstream packed layout."""
    import torch
    extra = video_row_count-control_rows.shape[0]
    if extra < 0: raise RuntimeError('ControlNet и целевой видеоряд имеют разные размеры.')
    if extra:
        control_rows = torch.cat([control_rows.new_zeros((extra,control_rows.shape[1])),control_rows])
    return control_rows.unsqueeze(0)


def run_pipeline(pipeline, request, progress, config):
    import torch
    # Control VAE encodes happen before upstream __call__, which has its own
    # no_grad decorator. Cover preparation too, otherwise it retains a VAE graph.
    with torch.inference_mode():
        return _run_pipeline(pipeline,request,progress,config)


def _run_pipeline(pipeline, request, progress, config):
    import torch
    from PIL import Image
    from videox_fun.pipeline.pipeline_minimax_h3 import (
        MiniMaxH3Pipeline,MiniMaxH3VideoReference,MiniMaxH3ImageReference,align_num_frames)
    count = align_num_frames(max(124,request.frame_count))
    references = []
    if request.source:
        frames = [Image.frombytes('RGB',(frame.width,frame.height),frame.pixels) for frame in request.source.frames]
        frames += [frames[-1]]*(count-len(frames))
        references.append(MiniMaxH3VideoReference(frames=frames,fps=24))
    references.extend(MiniMaxH3ImageReference(image=Image.frombytes('RGB',(f.width,f.height),f.pixels))
                      for f in request.references)
    control_rows = None
    if request.controls:
        control_rows = pipeline.encode_control_video(video_tensor(request.controls[0].video,count),
            request.height,request.width,count)
    if request.generation_mask or request.anchors:
        mask = video_tensor(request.generation_mask,count,channels=1) if request.generation_mask else torch.ones(
            (1,1,count,request.height,request.width),dtype=torch.float32)
        source = video_tensor(request.source,count) if request.source else torch.zeros(
            (1,3,count,request.height,request.width),dtype=torch.float32)
        for anchor in request.anchors:
            image = Image.frombytes('RGB',(anchor.image.width,anchor.image.height),anchor.image.pixels)
            image = image.resize((request.width,request.height))
            import numpy as np
            source[0,:,anchor.index] = torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255
            mask[0,:,anchor.index] = 0
        inpaint = pipeline.encode_inpaint_condition(mask,source,request.height,request.width,count)
        if control_rows is None:
            columns = pipeline.vae_latent_channels
            patch = pipeline.patch_size
            columns *= patch[0]*patch[1]*patch[2]
            control_rows = inpaint.new_zeros((inpaint.shape[0],columns))
        control_rows = torch.cat([control_rows,inpaint],dim=-1)
        del mask,source,inpaint
    if control_rows is not None:
        # Match upstream's pure-control path: absent inpaint channels are zeros,
        # not a VAE encoding of an invented all-white mask / empty video.
        control_rows = pipeline.align_control_rows_width(control_rows)
    current_step = [0]
    resident_rows = [None]
    strength = float(config.get('control_strength',0.8))
    end = float(config.get('control_end',0.6))
    if not 0<=strength<=2 or not 0<end<=1:
        raise ValueError('Недопустимая сила или длительность ControlNet.')
    def add_control(module,args,kwargs):
        if args: raise RuntimeError('H3 transformer changed its forward contract.')
        device = kwargs['hidden_states'].device
        size = kwargs['video_indices'].shape[0]
        rows = resident_rows[0]
        if rows is None or rows.device != device or rows.shape[1] != size:
            rows = pad_control_rows(control_rows,size).to(device)
            resident_rows[0] = rows
        kwargs['control_rows'] = rows
        kwargs['control_context_scale'] = strength if current_step[0]/request.steps<end else 0
        return args,kwargs
    hook = pipeline.transformer.register_forward_pre_hook(add_control,with_kwargs=True) if control_rows is not None else None
    def step(pipe,index,timestep,values):
        current_step[0] = index+1
        if progress: progress(min(index+1,request.steps),request.steps)
        return values
    try:
        with torch.inference_mode():
            output = MiniMaxH3Pipeline.__call__(pipeline,prompt=request.prompt,references=references or None,
                height=request.height,width=request.width,num_frames=count,num_inference_steps=request.steps,
                guidance_scale=1.0,generator=torch.Generator(device='cuda').manual_seed(request.seed),
                flow_shift=12.0,audio_flow_shift=3.0,output_type='pil',callback_on_step_end=step)
        frames = output.videos[0]
        if progress: progress(request.steps,request.steps)
        return frames,output.audio,output.sampling_rate
    finally:
        if hook is not None: hook.remove()
        resident_rows[0] = None
        del control_rows

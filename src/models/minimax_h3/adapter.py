"""Translate the stable engine contract to the native H3 runtime."""
import gc
from core.model_adapter import Audio, Capabilities, Frame, Video, GenerationResult, VFXModelAdapter


class MiniMaxH3Adapter(VFXModelAdapter):
    def __init__(self, config, options):
        self.config = dict(config)
        self.dtype = options.get('dtype',config.get('dtype','bfloat16'))
        self.cpu_offload = options.get('cpu_offload',config.get('cpu_offload',True))
        if self.dtype not in ('float16','bfloat16') or type(self.cpu_offload) is not bool:
            raise ValueError('Недопустимая точность или режим памяти H3.')
        self.pipeline = None

    def capabilities(self):
        return Capabilities('minimax_h3',frozenset({'depth','edges','pose'}),1,True,'Full render not verified')

    def validate(self, request):
        if request.width%32 or request.height%32 or min(request.width,request.height)<32:
            raise ValueError('Размеры H3 должны делиться на 32.')
        if request.fps != 24 or not 1<=request.frame_count<=226:
            raise ValueError('H3 использует 24 FPS и части до 226 кадров.')
        if request.guidance != 1 or request.negative_prompt.strip():
            raise ValueError('H3 использует guidance 1 и промпт без negative prompt.')
        if not 2<=request.steps<=100:
            raise ValueError('Для H3 задайте от 2 до 100 шагов. Базовый режим качества — 50.')
        if len(request.controls)>1 or any(c.kind not in self.capabilities().controls for c in request.controls):
            raise ValueError('Недопустимый поток управления H3.')
        if request.generation_mask and not request.source:
            raise ValueError('Для маски H3 нужен исходник.')
        if any(anchor.index<0 or anchor.index>=request.frame_count for anchor in request.anchors):
            raise ValueError('Граничный кадр H3 выходит за пределы части.')
        if len(request.references)>9:
            raise ValueError('H3 поддерживает до 9 референсов.')

    def load(self):
        if self.pipeline is not None: return
        from .native import load_pipeline
        def stage(text):
            callback = getattr(self,'_event_callback',None)
            if callback: callback({'type':'stage','stage':text})
        self.pipeline = load_pipeline(self.config,self.cpu_offload,self.dtype,stage)

    def unload(self):
        pipeline,self.pipeline = self.pipeline,None
        if pipeline is not None:
            pipeline.maybe_free_model_hooks()
        del pipeline
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def generate(self, request, progress=None):
        self.validate(request)
        if self.pipeline is None: raise RuntimeError('MiniMax H3 не загружена.')
        from .native import run_pipeline
        frames,audio,sample_rate = run_pipeline(self.pipeline,request,progress,self.config)
        result = tuple(Frame(request.width,request.height,frame.convert('RGB').tobytes())
                       for frame in frames[:request.frame_count])
        if len(result)!=request.frame_count:
            raise RuntimeError('H3 вернула неполный отрывок.')
        # Anchors are passed into native inpaint conditioning. Preserve the exact
        # shared boundary pixel as well, avoiding a second differently decoded copy.
        result = list(result)
        for anchor in request.anchors:
            if (anchor.image.width,anchor.image.height)==(request.width,request.height):
                result[anchor.index] = anchor.image
        import numpy as np
        waveform = audio.detach().float().cpu().numpy() if hasattr(audio,'detach') else np.asarray(audio)
        if waveform.ndim==3 and waveform.shape[0]==1: waveform=waveform[0]
        if waveform.ndim!=2 or waveform.shape[0] not in (1,2) or not np.isfinite(waveform).all():
            raise RuntimeError('H3 вернула некорректный звук.')
        waveform = waveform[:,:round(request.frame_count/24*sample_rate)]
        pcm = (np.clip(waveform.T,-1,1)*32767).round().astype('<i2').tobytes()
        sound = Audio(int(sample_rate),waveform.shape[0],pcm)
        return GenerationResult(Video(tuple(result),24),'minimax_h3',request.seed,sound)

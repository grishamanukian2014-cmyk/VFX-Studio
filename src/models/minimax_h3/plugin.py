"""Capabilities and file checks without loading any neural network."""
import hashlib
import json
from pathlib import Path

from core.model_adapter import GenerationRequest
from .adapter import MiniMaxH3Adapter

MODEL_REVISION = '12253298adb81e36757eabebb81d2ba1c0cc70cc'
CONTROL_REVISION = '7d2c95de2e351ed6a0b360af45f62daa04c26f88'
VIDEOX_REVISION = 'ad03d884958b70cb53c0cbb8b5aa227955930db8'


class MiniMaxH3Plugin:
    def describe(self):
        return {'name':'MiniMax H3 · native', 'source':True, 'mask':True,
                'references':True, 'end_frame':True, 'frame_anchors':True,
                'controls':['depth','edges','pose'], 'max_control_streams':1,'source_with_controls':True,
                'default_steps':50,'default_guidance':1,
                'dimension_multiple':32, 'frame_multiple':17, 'frame_offset':5,
                'default_chunk_frames':226, 'min_inference_frames':124, 'fixed_fps':24, 'max_long_side':1344,
                'parallel_attention_group_sizes':[1],
                'validation':'Native integration candidate; full model render and workflow quality not verified',
                'options':{'dtype':['bfloat16','float16'], 'cpu_offload':{'type':'boolean','default':True}}}

    def validate(self, spec, config):
        adapter = self.create(config, spec.get('options',{}))
        from core.timeline import aligned_count, window_capacity
        count = aligned_count(min(spec['frames'],window_capacity(spec,{'config':config},self.describe())),17,5)
        adapter.validate(GenerationRequest(spec['prompt'],spec['width'],spec['height'],count,
            spec['fps'],spec['seed'],spec['steps'],spec['guidance'],spec.get('negative_prompt','')))
        inputs = spec.get('inputs',{})
        controls = inputs.get('controls',{})
        if len(controls)>1 or set(controls)-{'depth','edges','pose'}:
            raise ValueError('H3 принимает один объединённый поток depth, edges или pose.')
        if inputs.get('mask') and not inputs.get('source'):
            raise ValueError('Для маски H3 нужен исходник.')
        if len(inputs.get('references',[]))>9:
            raise ValueError('H3 поддерживает максимум 9 изображений.')

    def create(self, config, options):
        if set(options)-{'dtype','cpu_offload'}:
            raise ValueError('Неизвестные параметры MiniMax H3.')
        return MiniMaxH3Adapter(config,options)

    def status(self, config):
        root = Path(config['model_dir'])
        required = ['model_index.json','transformer_ref/config.json','vae/config.json',
                    'audio_vae/config.json','text_encoder/config.json','tokenizer/tokenizer_config.json',
                    'processor/preprocessor_config.json','scheduler/scheduler_config.json',
                    'audio_scheduler/scheduler_config.json']
        missing = [name for name in required if not (root/name).is_file()]
        files = [root/name for name in required if (root/name).is_file()]
        for component, base in [('transformer_ref','diffusion_pytorch_model'),('vae','diffusion_pytorch_model'),
                                ('audio_vae','diffusion_pytorch_model'),('text_encoder','model')]:
            index = root/component/(base+'.safetensors.index.json')
            try:
                names = set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {base+'.safetensors'}
                for name in sorted(names):
                    path = root/component/name
                    if not path.is_file(): missing.append(component+'/'+name)
                    else: files.append(path)
                if index.is_file(): files.append(index)
            except (ValueError,KeyError,TypeError):
                missing.append(component+'/invalid-index')
        control = Path(config['control_checkpoint'])
        if not control.is_file(): missing.append('Fun ControlNet Union 2.0')
        else: files.append(control)
        records = [(str(path.resolve()),path.stat().st_size,path.stat().st_mtime_ns) for path in files]
        fingerprint = hashlib.sha256(json.dumps([records,config],sort_keys=True).encode()).hexdigest()
        return {'available':not missing, 'files_ready':not missing,'missing':missing,
                'unavailable_reason':'Требуется подготовка H3: '+', '.join(missing),
                'model_path':str(root),'model_bytes':sum(path.stat().st_size for path in files),
                'fingerprint':fingerprint, 'residency_fingerprint':fingerprint,
                'validation':self.describe()['validation']}

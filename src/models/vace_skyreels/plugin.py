"""VACE-specific constraints, configuration and local file readiness."""
from pathlib import Path
import hashlib
import json
from .adapter import LocalModelFiles, VaceSkyreelsAdapter


class VaceSkyreelsPlugin:
    def check_prompt_budget(self,prompt,config,python,*,negative_prompt=''):
        """Probe the real native512-token boundary without loading the14B model."""
        tokenizer = Path(config['components'])/'tokenizer'
        if not tokenizer.is_dir() or not Path(python).is_file():
            return {'status':'not_evaluated','limit':512,'reason':'Native Python/tokenizer unavailable'}
        import os, subprocess
        try:
            process = subprocess.run([str(python),str(Path(__file__).with_name('prompt_budget.py'))],
                input=json.dumps({'prompt':prompt,'negative_prompt':negative_prompt,
                                  'components':config['components']},ensure_ascii=False),
                text=True,encoding='utf-8',capture_output=True,timeout=45,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                     'USE_TORCH':'0','USE_TF':'0',
                     'PYTHONIOENCODING':'utf-8'},
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if process.returncode or len(process.stdout)>8192:
                raise ValueError('Native tokenizer probe failed: '+process.stderr[-1500:])
            result = json.loads(process.stdout)
            if (result.get('status')!='checked' or type(result.get('tokens')) is not int or
                    result['tokens']<0 or type(result.get('negative_tokens')) is not int or
                    result['negative_tokens']<0 or result.get('limit')!=512 or type(result.get('fits')) is not bool):
                raise ValueError('Invalid native tokenizer response')
            return result
        except subprocess.TimeoutExpired as exc:
            raise ValueError('Native tokenizer check timed out; no video inference started') from exc

    def describe(self):
        return {'name': 'VACE / SkyReels V3', 'controls': ['depth', 'edges', 'pose', 'flow', 'scribble', 'grayscale'],
            'max_control_streams': 1, 'source_with_controls': False, 'source': True, 'mask': True, 'references': True,
            'dimension_multiple': 16, 'frame_multiple': 4, 'frame_offset': 1,
            'end_frame': True, 'frame_anchors': True, 'default_chunk_frames': 17,
            'parallel_attention_group_sizes': [1,2,4,8],
            'options': {'dtype': ['bfloat16', 'float16'],
                        'cpu_offload': {'type': 'boolean', 'label': 'Выгрузка GPU → CPU', 'default': True,
                            'warning': 'Без выгрузки GPU → CPU VACE 14B целиком размещается на GPU. '
                                       'Расход VRAM значительно возрастает. '
                                       'Перед загрузкой полного трансформера движок проверит доступную VRAM.'}},
            'validation': 'Local FP16 smoke test passed; quality/larger workloads UNKNOWN'}

    def validate(self, spec, config):
        from core.model_adapter import GenerationRequest
        from core.timeline import windows
        if not isinstance(spec['frames'],int) or spec['frames'] < 1: raise ValueError('Invalid video length')
        capacity = config.get('chunk_frames',self.describe()['default_chunk_frames'])
        count = next(windows(spec['frames'],capacity)).padded
        adapter = self.create(config, spec.get('options', {}))
        adapter.validate(GenerationRequest(spec['prompt'], spec['width'], spec['height'], count,
            spec['fps'], spec['seed'], spec['steps'], spec['guidance'], spec.get('negative_prompt', '')))
        inputs = spec.get('inputs', {})
        controls = inputs.get('controls', {})
        if len(controls) > 1 or (controls and inputs.get('source')):
            raise ValueError('VACE принимает исходник ИЛИ один control-видеопоток: глубину, контуры и т. д.')
        if set(controls) - set(self.describe()['controls']):
            raise ValueError('Этот тип управления не поддерживается VACE.')
        if inputs.get('mask') and not inputs.get('source'):
            raise ValueError('Для маски требуется исходное видео.')

    def create(self, config, options):
        if set(options) - {'dtype', 'cpu_offload'}:
            raise ValueError('Unknown VACE option')
        cpu_offload = options.get('cpu_offload', config.get('cpu_offload', True))
        if type(cpu_offload) is not bool:
            raise ValueError('cpu_offload must be a boolean')
        offload_mode = config.get('offload_mode', 'adaptive')
        if options.get('cpu_offload') is True and offload_mode == 'none':
            offload_mode = 'sequential'
        return VaceSkyreelsAdapter(LocalModelFiles(Path(config['checkpoint']), Path(config['components'])),
            dtype=options.get('dtype', config.get('dtype', 'float16')), cpu_offload=cpu_offload,
            offload_mode=offload_mode, device=config.get('cuda_device', 'auto'), cache_dir=config.get('cache_dir'))

    def status(self, config):
        checkpoint, components = Path(config['checkpoint']), Path(config['components'])
        missing = []
        required = ['model_index.json', 'transformer/config.json', 'vae/config.json',
            'vae/diffusion_pytorch_model.safetensors', 'text_encoder/config.json',
            'tokenizer/tokenizer_config.json', 'tokenizer/spiece.model', 'scheduler/scheduler_config.json']
        for relative in required:
            if not (components / relative).is_file(): missing.append(relative)
        index = components / 'text_encoder/model.safetensors.index.json'
        if index.is_file():
            try:
                for name in set(json.loads(index.read_text())['weight_map'].values()):
                    if not (components / 'text_encoder' / name).is_file(): missing.append('text_encoder/'+name)
            except (ValueError, KeyError): missing.append('invalid text encoder index')
        elif not (components / 'text_encoder/model.safetensors').is_file():
            missing.append('text encoder weights')
        fingerprint = None
        residency_fingerprint = None
        size = 0
        if checkpoint.is_file():
            size = checkpoint.stat().st_size
            fingerprint = hashlib.sha256((str(checkpoint.resolve()) + str(checkpoint.stat().st_mtime_ns)
                + str(size) + json.dumps(config, sort_keys=True)).encode()).hexdigest()[:20]
            # Preserve the historical request/checkpoint fingerprint. Warm
            # process reuse additionally tracks every component's file identity.
            records = []
            for path in [checkpoint] + sorted(components.rglob('*')):
                if path.is_file():
                    stat = path.stat()
                    records.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
            residency_fingerprint = hashlib.sha256(json.dumps(
                {'files':records,'config':config},sort_keys=True).encode()).hexdigest()
        else: missing.append('merge checkpoint')
        return {'available': not missing, 'unavailable_reason': 'Отсутствуют файлы модели: '+', '.join(missing),
            'files_ready': not missing, 'missing': missing, 'model_bytes': size,
            'model_path': str(checkpoint), 'fingerprint': fingerprint,
            'residency_fingerprint': residency_fingerprint,
            'validation': 'Local FP16 smoke test passed; quality/larger workloads UNKNOWN'}

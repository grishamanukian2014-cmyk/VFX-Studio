"""Step recovery for the inspected Diffusers 0.35.1 Wan VACE / flow UniPC path.

Imports stay lightweight for callers that only read progress metadata. State is
CPU safetensors plus an atomic JSON pointer; no Python object deserialization.
"""
from contextlib import AbstractContextManager
from hashlib import sha256
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4


FORMAT = 'vfx-adapter-step-checkpoint'
VERSION = 1
_STATE_NAME = re.compile(r'state-[0-9a-f]{32}\.safetensors\Z')
_TEMP_NAME = re.compile(r'\.(?:state|latest)-[0-9a-f]{32}\.tmp\Z')
_SUPPORTED_CONFIG = {
    'solver_order': 2, 'prediction_type': 'flow_prediction', 'use_flow_sigmas': True,
    'solver_type': 'bh2', 'predict_x0': True, 'lower_order_final': True,
    'thresholding': False, 'flow_shift': 3.0, 'solver_p': None,
    'use_karras_sigmas': False, 'use_exponential_sigmas': False, 'use_beta_sigmas': False,
    'use_dynamic_shifting': False,
}


class StepCheckpointError(ValueError):
    pass


def _metadata(directory):
    path = Path(directory) / 'latest.json'
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('Metadata exceeds 1 MiB')
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('format') != FORMAT or data.get('version') != VERSION:
            raise ValueError('Unknown checkpoint format')
        for key in ('chunk', 'seed', 'completed_steps', 'total_steps'):
            if type(data.get(key)) is not int:
                raise ValueError('Invalid ' + key)
        if (data['chunk'] < 0 or not 0 <= data['seed'] < 2**63
                or not 1 <= data['completed_steps'] <= data['total_steps']):
            raise ValueError('Invalid checkpoint progress')
        if not isinstance(data.get('request_identity'), str) or not data['request_identity']:
            raise ValueError('Missing request identity')
        if not isinstance(data.get('state_file'), str) or not _STATE_NAME.fullmatch(data['state_file']):
            raise ValueError('Invalid state filename')
        return data
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise StepCheckpointError('Invalid denoising checkpoint metadata: ' + str(exc)) from exc


def read_step_summary(directory, request_identity=None):
    """Read JSON only; invalid or unrelated metadata is not a progress claim."""
    try:
        data = _metadata(directory)
    except StepCheckpointError:
        return None
    if data is None or (request_identity is not None and data['request_identity'] != request_identity):
        return None
    return {key: data[key] for key in ('chunk', 'completed_steps', 'total_steps')}


def _owned_path(directory, name):
    if not isinstance(name, str) or not _STATE_NAME.fullmatch(name):
        raise StepCheckpointError('Invalid denoising state filename')
    path = directory / name
    if path.resolve().parent != directory.resolve():
        raise StepCheckpointError('Denoising state points outside its checkpoint directory')
    return path


def _digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _runtime(pipeline):
    import torch
    import diffusers
    device = pipeline._execution_device
    hardware = {'device': str(device)}
    if device.type == 'cuda':
        hardware.update(name=torch.cuda.get_device_name(device),
                        capability=list(torch.cuda.get_device_capability(device)))
    vae = pipeline.vae
    runtime = {
        'python': sys.version.split()[0], 'executable': str(Path(sys.executable).resolve()),
        'diffusers': diffusers.__version__, 'torch': str(torch.__version__),
        'accelerate': package_version('accelerate'), 'safetensors': package_version('safetensors'),
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'hardware': hardware,
        'transformer_dtype': str(pipeline.transformer.dtype), 'vae_dtype': str(vae.dtype),
        'vae_tiling': {key: getattr(vae, key, None) for key in (
            'use_tiling', 'use_slicing', 'tile_sample_min_height', 'tile_sample_min_width',
            'tile_sample_stride_height', 'tile_sample_stride_width')},
    }
    parallel = getattr(pipeline.transformer, '_vfx_parallel_attention_config', None)
    if parallel is not None:
        runtime['parallel_attention'] = json.loads(json.dumps(parallel, allow_nan=False))
    return runtime


def _config(scheduler):
    # Normalize frozen configuration to JSON types before exact comparison.
    value = json.loads(json.dumps(dict(scheduler.config), sort_keys=True, allow_nan=False))
    if '_use_default_values' in value:
        value['_use_default_values'] = sorted(value['_use_default_values'])
    return value


class ResumeSchedulerProxy:
    """The pipeline sees a tail; the real UniPC keeps its full global schedule."""
    def __init__(self, scheduler, session):
        self._scheduler, self._session = scheduler, session

    def __getattr__(self, name):
        return getattr(self._scheduler, name)

    @property
    def timesteps(self):
        return self._scheduler.timesteps[self._session.start_step:]

    def set_timesteps(self, num_inference_steps, device=None, **kwargs):
        self._scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        self._session.restore_scheduler(self._scheduler, device)


class StepCheckpointSession(AbstractContextManager):
    """One adapter generation / chunk; unsupported paths retain chunk recovery.

    Context keys: directory, request_identity, chunk, seed, resume. The engine
    owns input/backend fingerprinting in request_identity and serializes jobs.
    """
    def __init__(self, pipeline, context, total_steps, latent_shape=None):
        import torch
        import diffusers
        from diffusers import UniPCMultistepScheduler
        self.pipeline, self.scheduler = pipeline, pipeline.scheduler
        self.start_step, self.latents, self._tensors = 0, None, None
        self.supported, self.reason = True, None
        self.directory = Path(context['directory']).resolve()
        self.identity, self.chunk, self.seed = context['request_identity'], context['chunk'], context['seed']
        self.total_steps, self.latent_shape = total_steps, tuple(latent_shape) if latent_shape is not None else None
        if (not isinstance(self.identity, str) or not self.identity or type(self.chunk) is not int
                or self.chunk < 0 or type(self.seed) is not int or not 0 <= self.seed < 2**63
                or type(total_steps) is not int or total_steps < 1 or type(context.get('resume')) is not bool):
            raise StepCheckpointError('Invalid adapter checkpoint context')
        self.generator = torch.Generator('cpu').manual_seed(self.seed)
        self._latest_blob = None
        if (diffusers.__version__ != '0.35.1' or type(self.scheduler) is not UniPCMultistepScheduler
                or self.scheduler.solver_p is not None
                or any(self.scheduler.config.get(k) != v for k, v in _SUPPORTED_CONFIG.items())
                or self.scheduler.disable_corrector
                or getattr(pipeline.transformer, 'is_cache_enabled', False)
                or getattr(pipeline.transformer, 'training', False)):
            self.supported, self.reason = False, 'Step recovery UNKNOWN for this scheduler/runtime/cache configuration'
        saved = _metadata(self.directory) if context['resume'] else None
        if saved is not None:
            if saved['request_identity'] != self.identity:
                raise StepCheckpointError('Denoising checkpoint belongs to different inputs or backend')
            self._latest_blob = saved['state_file']
            if saved['chunk'] == self.chunk:
                if not self.supported:
                    raise StepCheckpointError('Saved denoising state is incompatible: ' + self.reason)
                if saved['seed'] != self.seed or saved['total_steps'] != total_steps:
                    raise StepCheckpointError('Denoising checkpoint seed or step count differs from the request')
                self._load(saved)
            elif saved['chunk'] > self.chunk:
                raise StepCheckpointError('Denoising checkpoint is ahead of the requested chunk')
        if self.supported:
            self.runtime, self.scheduler_config = _runtime(pipeline), _config(self.scheduler)

    def _load(self, saved):
        import torch
        from safetensors.torch import load_file
        try:
            if saved.get('runtime') != _runtime(self.pipeline) or saved.get('scheduler_config') != _config(self.scheduler):
                raise StepCheckpointError('Denoising checkpoint runtime or scheduler configuration changed')
            if saved.get('scheduler_class') != type(self.scheduler).__name__:
                raise StepCheckpointError('Denoising checkpoint scheduler changed')
            file = _owned_path(self.directory, saved['state_file'])
            if file.stat().st_size != saved.get('state_bytes') or _digest(file) != saved.get('state_sha256'):
                raise StepCheckpointError('Denoising checkpoint state file is corrupt or incomplete')
            # Copy out of safetensors' mapping so Windows can remove superseded
            # blobs while this resumed session still owns its CPU histories.
            tensors = {key: value.clone() for key, value in load_file(str(file), device='cpu').items()}
            if set(tensors) != set(saved['tensor_specs']):
                raise StepCheckpointError('Denoising checkpoint tensor keys differ from metadata')
            for key, value in tensors.items():
                if saved['tensor_specs'][key] != {'shape': list(value.shape), 'dtype': str(value.dtype)}:
                    raise StepCheckpointError('Denoising checkpoint tensor layout changed: ' + key)
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise StepCheckpointError('Non-finite denoising checkpoint tensor: ' + key)
            completed, dynamic = saved['completed_steps'], saved['scheduler_state']
            order = self.scheduler.config.solver_order
            present = [i >= order - completed for i in range(order)]
            required = {'latents', 'last_sample', 'timesteps', 'sigmas', 'generator_state'} | {
                'model_output_' + str(i) for i, exists in enumerate(present) if exists}
            if set(tensors) != required or dynamic.get('model_output_present') != present:
                raise StepCheckpointError('Denoising checkpoint has an invalid solver history')
            if (dynamic.get('step_index') != completed or dynamic.get('begin_index') is not None
                    or dynamic.get('lower_order_nums') != min(completed, order)
                    or dynamic.get('this_order') != min(order, self.total_steps - completed + 1, completed)
                    or dynamic.get('num_inference_steps') != self.total_steps):
                raise StepCheckpointError('Denoising checkpoint solver counters are inconsistent')
            reference = type(self.scheduler).from_config(self.scheduler.config)
            reference.set_timesteps(self.total_steps, device='cpu')
            if not torch.equal(tensors['timesteps'], reference.timesteps) or not torch.equal(tensors['sigmas'], reference.sigmas):
                raise StepCheckpointError('Denoising checkpoint schedule differs from the full requested schedule')
            if saved.get('full_schedule') != {'timesteps': reference.timesteps.tolist(), 'sigmas': reference.sigmas.tolist()}:
                raise StepCheckpointError('Denoising checkpoint schedule metadata is inconsistent')
            expected_history = [None if completed < order - i else int(reference.timesteps[completed - order + i])
                                for i in range(order)]
            if dynamic.get('timestep_list') != expected_history:
                raise StepCheckpointError('Denoising checkpoint timestep history is inconsistent')
            shape = tuple(tensors['latents'].shape)
            if (len(shape) != 5 or shape[0] != 1 or (self.latent_shape is not None and shape != self.latent_shape)
                    or tensors['latents'].dtype != torch.float32):
                raise StepCheckpointError('Denoising checkpoint latent shape or dtype differs from the request')
            for key in required - {'timesteps', 'sigmas', 'generator_state'}:
                if tuple(tensors[key].shape) != shape or tensors[key].dtype != torch.float32:
                    raise StepCheckpointError('Denoising checkpoint solver tensor shape or dtype is invalid')
            if saved.get('generator_device') != 'cpu':
                raise StepCheckpointError('Denoising checkpoint generator device is incompatible')
            self.generator.set_state(tensors['generator_state'])
            self.start_step, self.latents = completed, tensors['latents']
            self._tensors, self._saved = tensors, saved
        except StepCheckpointError:
            raise
        except Exception as exc:
            raise StepCheckpointError('Cannot restore denoising checkpoint: ' + str(exc)) from exc

    def restore_scheduler(self, scheduler, device):
        import torch
        data, tensors = self._saved['scheduler_state'], self._tensors
        if not torch.equal(scheduler.timesteps.cpu(), tensors['timesteps']) or not torch.equal(scheduler.sigmas, tensors['sigmas']):
            raise StepCheckpointError('Pipeline generated a different denoising schedule during resume')
        # Keep full timesteps and CPU sigmas. Histories must share the latent device.
        scheduler.model_outputs = [tensors['model_output_' + str(i)].to(device=device) if exists else None
                                   for i, exists in enumerate(data['model_output_present'])]
        scheduler.timestep_list = [torch.tensor(value, dtype=scheduler.timesteps.dtype, device=device)
                                  if value is not None else None for value in data['timestep_list']]
        scheduler.last_sample = tensors['last_sample'].to(device=device)
        scheduler.lower_order_nums, scheduler.this_order = data['lower_order_nums'], data['this_order']
        scheduler._step_index, scheduler._begin_index = data['step_index'], data['begin_index']
        scheduler.num_inference_steps = data['num_inference_steps']

    def __enter__(self):
        if self.start_step:
            # Bypass DiffusionPipeline.__setattr__: this temporary execution view
            # must not register a proxy as a saved pipeline component.
            object.__setattr__(self.pipeline, 'scheduler', ResumeSchedulerProxy(self.scheduler, self))
        return self

    def __exit__(self, *exc):
        object.__setattr__(self.pipeline, 'scheduler', self.scheduler)
        return False

    def record(self, completed, timestep, latents):
        if not self.supported:
            return
        import torch
        from safetensors.torch import save_file
        scheduler = self.scheduler
        if (type(completed) is not int or not 1 <= completed <= self.total_steps
                or scheduler.step_index != completed or int(timestep) != int(scheduler.timesteps[completed - 1])):
            raise StepCheckpointError('Checkpoint callback is not at a completed global scheduler step')
        values = {'latents': latents, 'last_sample': scheduler.last_sample,
                  'timesteps': scheduler.timesteps, 'sigmas': scheduler.sigmas,
                  'generator_state': self.generator.get_state()}
        values.update({'model_output_' + str(i): value for i, value in enumerate(scheduler.model_outputs) if value is not None})
        tensors = {key: value.detach().to(device='cpu', copy=True).contiguous() for key, value in values.items()}
        if any(value.is_floating_point() and not bool(torch.isfinite(value).all()) for value in tensors.values()):
            raise StepCheckpointError('Refusing to save non-finite denoising state')
        if latents.dtype != torch.float32 or (self.latent_shape is not None and tuple(latents.shape) != self.latent_shape):
            raise StepCheckpointError('Unexpected denoising latent shape or dtype')
        token = uuid4().hex
        name = 'state-' + token + '.safetensors'
        self.directory.mkdir(parents=True, exist_ok=True)
        file, temporary = _owned_path(self.directory, name), self.directory / ('.state-' + token + '.tmp')
        manifest_tmp = self.directory / ('.latest-' + token + '.tmp')
        committed = False
        try:
            save_file(tensors, str(temporary))
            with temporary.open('r+b') as stream:
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, file)
            data = {
                'format': FORMAT, 'version': VERSION, 'request_identity': self.identity,
                'chunk': self.chunk, 'seed': self.seed, 'completed_steps': completed, 'total_steps': self.total_steps,
                'state_file': name, 'previous_state_file': self._latest_blob,
                'state_sha256': _digest(file), 'state_bytes': file.stat().st_size,
                'runtime': self.runtime, 'scheduler_class': type(scheduler).__name__,
                'scheduler_config': self.scheduler_config, 'generator_device': 'cpu',
                'full_schedule': {'timesteps': tensors['timesteps'].tolist(), 'sigmas': tensors['sigmas'].tolist()},
                'scheduler_state': {
                    'step_index': scheduler.step_index, 'begin_index': scheduler.begin_index,
                    'lower_order_nums': scheduler.lower_order_nums, 'this_order': scheduler.this_order,
                    'num_inference_steps': scheduler.num_inference_steps,
                    # UniPC.set_timesteps resets model outputs but leaves old
                    # timestep_list entries. Empty history slots have no effect
                    # on its solver and are stored canonically as None.
                    'timestep_list': [None if output is None else int(value)
                                      for value, output in zip(scheduler.timestep_list, scheduler.model_outputs)],
                    'model_output_present': [value is not None for value in scheduler.model_outputs]},
                'tensor_specs': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)} for key, value in tensors.items()},
            }
            with manifest_tmp.open('xb') as stream:
                stream.write(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8'))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(manifest_tmp, self.directory / 'latest.json')
            committed = True
            self._latest_blob = name
            keep = {name, data['previous_state_file']}
            for path in self.directory.iterdir():
                owned = _STATE_NAME.fullmatch(path.name) or _TEMP_NAME.fullmatch(path.name)
                if owned and path.name not in keep and path.resolve().parent == self.directory:
                    try:
                        path.unlink()
                    except OSError:
                        # A Windows scanner may briefly own a file; next step retries.
                        pass
        finally:
            for path in (temporary, manifest_tmp) + (() if committed else (file,)):
                if path.exists() and path.resolve().parent == self.directory:
                    path.unlink()

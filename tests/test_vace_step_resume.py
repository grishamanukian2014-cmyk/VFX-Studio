"""Real installed UniPC and native WanVACE loop; no model files or downloads.

Run with D:\\AI\\VFXRuntime\\Scripts\\python.exe -B tests/test_vace_step_resume.py.
Lightweight application runtimes skip the ML-dependent checks.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from models.vace_skyreels.step_checkpoint import (
    StepCheckpointError, StepCheckpointSession, read_step_summary)

try:
    import torch
    from diffusers import UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel
    from safetensors.torch import load_file, save_file
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False


@unittest.skipUnless(ML_AVAILABLE, 'Requires the actual torch / Diffusers ML runtime')
class StepResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / 'steps'
        self.shape = (1, 16, 2, 4, 4)

    def tearDown(self):
        self.temp.cleanup()

    def context(self, resume=False, **changes):
        return {'directory': self.directory, 'request_identity': 'request-and-backend-fingerprint',
                'chunk': 1, 'seed': 42, 'resume': resume, **changes}

    def scheduler(self, **changes):
        return UniPCMultistepScheduler(prediction_type='flow_prediction', use_flow_sigmas=True,
                                      flow_shift=3.0, **changes)

    def pipeline(self, scheduler=None):
        return SimpleNamespace(scheduler=scheduler or self.scheduler(), _execution_device=torch.device('cpu'),
                               transformer=SimpleNamespace(dtype=torch.float16, training=False, is_cache_enabled=False),
                               vae=SimpleNamespace(dtype=torch.float32))

    @staticmethod
    def prediction(latents, timestep):
        # A deterministic, sample-dependent prediction exercises the real
        # flow conversion and UniPC corrector, with native FP16 model outputs.
        return (latents.to(torch.float16) * .1 + timestep.float() * .00001).to(torch.float16)

    def make_checkpoint(self, completed=3, total=30):
        pipeline = self.pipeline()
        session = StepCheckpointSession(pipeline, self.context(), total, self.shape)
        pipeline.scheduler.set_timesteps(total, device='cpu')
        latents = torch.randn(self.shape, generator=session.generator, dtype=torch.float32)
        for timestep in pipeline.scheduler.timesteps[:completed]:
            latents = pipeline.scheduler.step(self.prediction(latents, timestep), timestep, latents, return_dict=False)[0]
        session.record(completed, timestep, latents)
        return pipeline, session, latents

    def test_real_unipc_all_30_splits_are_bit_exact_including_decode_only(self):
        total = 30
        baseline = self.scheduler()
        baseline.set_timesteps(total, device='cpu')
        expected = torch.randn(self.shape, generator=torch.Generator('cpu').manual_seed(42))
        for timestep in baseline.timesteps:
            expected = baseline.step(self.prediction(expected, timestep), timestep, expected, return_dict=False)[0]
        for completed in range(1, total + 1):
            with self.subTest(completed=completed):
                _, saved, _ = self.make_checkpoint(completed, total)
                expected_rng = torch.randn(4, generator=saved.generator)
                pipeline = self.pipeline()
                real = pipeline.scheduler
                session = StepCheckpointSession(pipeline, self.context(resume=True), total, self.shape)
                self.assertEqual(session.start_step, completed)
                with session:
                    pipeline.scheduler.set_timesteps(total, device='cpu')
                    self.assertEqual(len(pipeline.scheduler.timesteps), total - completed)
                    self.assertEqual(len(real.timesteps), total)
                    self.assertEqual(real.step_index, completed)
                    actual = session.latents
                    for timestep in pipeline.scheduler.timesteps:
                        actual = pipeline.scheduler.step(self.prediction(actual, timestep), timestep, actual, return_dict=False)[0]
                self.assertIs(pipeline.scheduler, real)
                self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(torch.equal(expected_rng, torch.randn(4, generator=session.generator)))
                self.assertTrue(torch.isfinite(actual).all())
                self.assertEqual(read_step_summary(self.directory),
                                 {'chunk': 1, 'completed_steps': completed, 'total_steps': total})
                self.assertLessEqual(len(list(self.directory.glob('state-*.safetensors'))), 2)

    def test_full_reference_latent_shape_must_match(self):
        self.make_checkpoint()
        with self.assertRaisesRegex(StepCheckpointError, 'shape'):
            StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, (1, 16, 3, 4, 4))

    def test_identity_seed_runtime_config_and_counters_rejected(self):
        self.make_checkpoint()
        for context in (self.context(resume=True, request_identity='changed'), self.context(resume=True, seed=43)):
            with self.assertRaises(StepCheckpointError):
                StepCheckpointSession(self.pipeline(), context, 30, self.shape)
        path = self.directory / 'latest.json'
        original = json.loads(path.read_text(encoding='utf-8'))
        for key in ('runtime', 'scheduler_config', 'scheduler_state'):
            data = json.loads(json.dumps(original))
            if key == 'runtime': data[key]['torch'] = 'different-runtime'
            elif key == 'scheduler_config': data[key]['flow_shift'] = 4
            else: data[key]['step_index'] += 1
            path.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(StepCheckpointError):
                StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, self.shape)
        path.write_text(json.dumps(original), encoding='utf-8')
        with self.assertRaises(StepCheckpointError):
            StepCheckpointSession(self.pipeline(), self.context(resume=True), 29, self.shape)
        self.assertIsNone(read_step_summary(self.directory, 'changed'))

    def test_corrupt_blobs_and_nonfinite_tensors_rejected(self):
        self.make_checkpoint()
        path = self.directory / 'latest.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        blob = self.directory / data['state_file']
        original = blob.read_bytes()
        blob.write_bytes(original[:-1])
        with self.assertRaisesRegex(StepCheckpointError, 'corrupt|incomplete'):
            StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, self.shape)
        blob.write_bytes(original)
        values = {key: value.clone() for key, value in load_file(str(blob)).items()}
        values['latents'].flatten()[0] = float('nan')
        save_file(values, str(blob))
        data['state_sha256'], data['state_bytes'] = sha256(blob.read_bytes()).hexdigest(), blob.stat().st_size
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(StepCheckpointError, 'Non-finite'):
            StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, self.shape)

    def test_unsupported_scheduler_is_explicit_and_does_not_save(self):
        pipeline = self.pipeline(self.scheduler(solver_order=3))
        session = StepCheckpointSession(pipeline, self.context(), 30, self.shape)
        self.assertFalse(session.supported)
        self.assertIn('UNKNOWN', session.reason)
        session.record(1, 1, None)
        self.assertFalse(self.directory.exists())
        self.make_checkpoint()
        with self.assertRaisesRegex(StepCheckpointError, 'incompatible'):
            StepCheckpointSession(pipeline, self.context(resume=True), 30, self.shape)

    def test_atomic_manifest_keeps_previous_on_failed_replace_and_bounded_files(self):
        pipeline, session, latents = self.make_checkpoint(1)
        first = (self.directory / 'latest.json').read_bytes()
        timestep = pipeline.scheduler.timesteps[1]
        latents = pipeline.scheduler.step(self.prediction(latents, timestep), timestep, latents, return_dict=False)[0]
        import os
        real_replace = os.replace
        def fail_manifest(source, destination):
            if Path(destination).name == 'latest.json': raise OSError('Intentional replacement failure')
            real_replace(source, destination)
        with patch('models.vace_skyreels.step_checkpoint.os.replace', side_effect=fail_manifest):
            with self.assertRaisesRegex(OSError, 'Intentional'):
                session.record(2, timestep, latents)
        self.assertEqual((self.directory / 'latest.json').read_bytes(), first)
        restored = StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, self.shape)
        self.assertEqual(restored.start_step, 1)
        session.record(2, timestep, latents)
        for completed, timestep in enumerate(pipeline.scheduler.timesteps[2:6], 3):
            latents = pipeline.scheduler.step(self.prediction(latents, timestep), timestep, latents, return_dict=False)[0]
            session.record(completed, timestep, latents)
        self.assertEqual(len(list(self.directory.glob('state-*.safetensors'))), 2)
        self.assertEqual(len(list(self.directory.glob('.*.tmp'))), 0)

    def test_invalid_state_basename_and_solver_tensor_shape_rejected(self):
        self.make_checkpoint()
        path = self.directory / 'latest.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        data['state_file'] = '../outside.safetensors'
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(StepCheckpointError):
            StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, self.shape)
        self.assertIsNone(read_step_summary(self.directory))
        self.make_checkpoint()
        data = json.loads(path.read_text(encoding='utf-8'))
        blob = self.directory / data['state_file']
        values = {key: value.clone() for key, value in load_file(str(blob)).items()}
        values['last_sample'] = values['last_sample'][:, :, :, :, :2].contiguous()
        save_file(values, str(blob))
        data['tensor_specs']['last_sample']['shape'] = list(values['last_sample'].shape)
        data['state_sha256'], data['state_bytes'] = sha256(blob.read_bytes()).hexdigest(), blob.stat().st_size
        path.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(StepCheckpointError, 'shape'):
            StepCheckpointSession(self.pipeline(), self.context(resume=True), 30, self.shape)

    def test_native_wan_pipeline_callback_proxy_and_empty_tail(self):
        class TinyNativePipeline(WanVACEPipeline):
            def encode_prompt(self, **kwargs):
                return torch.ones(1, 8, 16), -torch.ones(1, 8, 16)

            def preprocess_conditions(self, *args):
                return torch.zeros(1, 3, 5, 32, 32), torch.ones(1, 3, 5, 32, 32), [[]]

            def prepare_video_latents(self, *args):
                return torch.zeros(1, 32, 2, 4, 4)

            def prepare_masks(self, *args):
                return torch.ones(1, 64, 2, 4, 4)

        torch.manual_seed(123)
        transformer = WanVACETransformer3DModel(num_attention_heads=2, attention_head_dim=16,
            text_dim=16, freq_dim=16, ffn_dim=64, num_layers=2, vace_layers=[0]).eval()
        class TinyComponent(SimpleNamespace):
            pass
        vae = TinyComponent(temperal_downsample=[False, True, True], dtype=torch.float32)
        pipeline = TinyNativePipeline(tokenizer=TinyComponent(), text_encoder=TinyComponent(),
                                      transformer=transformer, vae=vae, scheduler=self.scheduler())
        pipeline.set_progress_bar_config(disable=True)
        arguments = dict(prompt='Native callback test', num_frames=5, height=32, width=32,
                         num_inference_steps=6, guidance_scale=2.0, output_type='latent')
        with torch.inference_mode():
            baseline = pipeline(generator=torch.Generator('cpu').manual_seed(42), **arguments).frames
            for split in (1, 3, 6):
                with self.subTest(split=split):
                    session = StepCheckpointSession(pipeline, self.context(), 6, self.shape)
                    def save_and_interrupt(pipe, step, timestep, kwargs):
                        session.record(step + 1, timestep, kwargs['latents'])
                        if step + 1 == split: raise RuntimeError('Intentional interruption after checkpoint')
                        return kwargs
                    with self.assertRaisesRegex(RuntimeError, 'Intentional interruption'):
                        with session:
                            pipeline(generator=session.generator, callback_on_step_end=save_and_interrupt, **arguments)
                    session = StepCheckpointSession(pipeline, self.context(resume=True), 6, self.shape)
                    real = pipeline.scheduler
                    callbacks = []
                    def resume_step(pipe, step, timestep, kwargs):
                        completed = session.start_step + step + 1
                        callbacks.append(completed)
                        session.record(completed, timestep, kwargs['latents'])
                        return kwargs
                    with session:
                        actual = pipeline(generator=session.generator, latents=session.latents,
                                          callback_on_step_end=resume_step, **arguments).frames
                    self.assertIs(pipeline.scheduler, real)
                    self.assertTrue(torch.equal(actual, baseline))
                    self.assertEqual(callbacks, list(range(split + 1, 7)))


if __name__ == '__main__':
    unittest.main(verbosity=2)

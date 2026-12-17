"""Exact cache checks against real Diffusers/Transformers, without downloaded weights.

Run with D:/AI/VFXRuntime/Scripts/python.exe tests/conditioning_runtime_checks.py.
The randomly initialized tiny models test execution semantics, not VFX quality.
"""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from PIL import Image
from diffusers import AutoencoderKLWan, WanVACEPipeline, WanVACETransformer3DModel, FlowMatchEulerDiscreteScheduler
from transformers import UMT5Config, UMT5EncoderModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from models.vace_skyreels.conditioning_cache import ConditioningCache, TensorStore
from models.vace_skyreels.low_memory import LowMemoryWanVACEPipeline


REPORT = {'torch': str(torch.__version__), 'cuda_available': torch.cuda.is_available(), 'checks': []}


def make_pipeline(device='cpu', low_memory=False):
    torch.manual_seed(187)
    vae = AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
        temperal_downsample=[False, True, True], latents_mean=[0.0]*4, latents_std=[1.0]*4).eval().to(device)
    text = UMT5EncoderModel(UMT5Config(vocab_size=8, d_model=4096, d_ff=16, d_kv=4,
        num_layers=1, num_heads=1, dropout_rate=0.0)).eval()
    tokenizer = Tokenizer(WordLevel({'[PAD]': 0, '[EOS]': 1, '[UNK]': 2, 'red': 3,
        'blue': 4, 'video': 5, 'mask': 6, 'reference': 7}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='[PAD]',
        eos_token='[EOS]', unk_token='[UNK]')
    transformer = WanVACETransformer3DModel(num_attention_heads=1, attention_head_dim=8,
        in_channels=4, out_channels=4, text_dim=4096, freq_dim=4, ffn_dim=16, num_layers=1,
        vace_layers=[0], vace_in_channels=72).eval().to(dtype=torch.float16 if low_memory else torch.float32)
    cls = LowMemoryWanVACEPipeline if low_memory else WanVACEPipeline
    return cls(tokenizer=tokenizer, text_encoder=text, transformer=transformer,
        vae=vae, scheduler=FlowMatchEulerDiscreteScheduler())


class RuntimeConditioningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def assert_identical(self, a, b):
        self.assertEqual(a.dtype, b.dtype)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(torch.equal(a, b), f'max difference {(a-b).abs().max().item()}')

    def exercise_vae(self, device):
        pipeline = make_pipeline(device)
        video = [Image.new('RGB', (32, 32), (30+i*20, 80, 190)) for i in range(5)]
        masks = [Image.new('RGB', (32, 32), (255, 255, 255)) for _ in range(5)]
        refs = [Image.new('RGB', (32, 16), (120, 20, 50))]
        args = dict(video=video, mask=masks, reference_images=refs, batch_size=1,
            height=32, width=32, num_frames=5, dtype=torch.float32, device=torch.device(device))
        with torch.inference_mode():
            baseline_inputs = pipeline.preprocess_conditions(**args)
            baseline = pipeline.prepare_video_latents(*baseline_inputs, device=device)
            decoded = pipeline.vae.decode(baseline[:, :4, 1:]).sample
            cache = ConditioningCache(pipeline, 'tiny-real-model', gpu_bytes=64*1024**2).install()
            first_inputs = pipeline.preprocess_conditions(**args)
            first = pipeline.prepare_video_latents(*first_inputs, device=device)
            self.assert_identical(first, baseline)
            again_inputs = pipeline.preprocess_conditions(**args)
            again = pipeline.prepare_video_latents(*again_inputs, device=device)
            self.assert_identical(again, baseline)
            self.assert_identical(pipeline.vae.decode(again[:, :4, 1:]).sample, decoded)
            self.assertEqual(cache.vae_hits, 3)
            if device == 'cuda':
                self.assertEqual(cache.store.d2h_bytes, 0)
            changed_video = list(video)
            changed_video[2] = Image.new('RGB', (32, 32), (230, 100, 40))
            changed_masks = list(masks)
            changed_masks[1] = Image.new('RGB', (32, 32), (0, 0, 0))
            changed_args = dict(args, video=changed_video, mask=changed_masks)
            dirty_inputs = pipeline.preprocess_conditions(**changed_args)
            self.assertEqual(cache.dirty_frames, 2)
            dirty = pipeline.prepare_video_latents(*dirty_inputs, device=device)
            self.assertEqual(cache.vae_hits, 4, 'unchanged reference must be reused')
            snapshot = cache.snapshot()
            cache.close()
            native_inputs = pipeline.preprocess_conditions(**changed_args)
            native = pipeline.prepare_video_latents(*native_inputs, device=device)
            self.assert_identical(dirty_inputs[0], native_inputs[0])
            self.assert_identical(dirty_inputs[1], native_inputs[1])
            self.assert_identical(dirty, native)
            # Actual spatially tiled encode must remain exact when reused, and
            # toggling tiling must invalidate a posterior from another algorithm.
            cache = ConditioningCache(pipeline, 'tiny-real-model', gpu_bytes=64*1024**2).install()
            prepared = pipeline.preprocess_conditions(**args)
            pipeline.prepare_video_latents(*prepared, device=device)
            pipeline.vae.enable_tiling(tile_sample_min_height=16, tile_sample_min_width=16,
                tile_sample_stride_height=8, tile_sample_stride_width=8)
            tiled_first = pipeline.prepare_video_latents(*prepared, device=device)
            self.assertEqual(cache.vae_hits, 0)
            tiled_again = pipeline.prepare_video_latents(*prepared, device=device)
            self.assert_identical(tiled_first, tiled_again)
            self.assertEqual(cache.vae_hits, 3)
            cache.close()
            REPORT['checks'].append({'device': device, 'real_vae_preprocess_encode_decode_bitexact': True,
                'changed_source_mask_reference_dependency': True, 'real_tiling_reuse_bitexact': True,
                'cache': snapshot})

    def test_cpu_real_vae(self):
        self.exercise_vae('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_real_vae_and_dirty_updates(self):
        self.exercise_vae('cuda')

    def test_real_umt5_native_and_low_memory_disk_cache(self):
        for low_memory in (False, True):
            pipeline = make_pipeline(low_memory=low_memory)
            with tempfile.TemporaryDirectory(prefix='vfx-conditioning-') as directory, torch.inference_mode():
                native = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='cpu')
                cache = ConditioningCache(pipeline, 'tiny-prompt-model', directory=directory).install()
                first = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='cpu')
                self.assert_identical(first, native)
                cache.close()
                cache = ConditioningCache(pipeline, 'tiny-prompt-model', directory=directory).install()
                calls = []
                handle = pipeline.text_encoder.register_forward_hook(lambda *args: calls.append(1))
                disk = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='cpu')
                self.assert_identical(disk, native)
                self.assertEqual(cache.disk_hits, 1)
                self.assertFalse(calls, 'disk cache hit must skip real UMT5 execution')
                handle.remove()
                cache.close()
                for path in Path(directory).rglob('*.safetensors'):
                    path.write_bytes(b'corrupt')
                cache = ConditioningCache(pipeline, 'tiny-prompt-model', directory=directory).install()
                repaired = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='cpu')
                self.assert_identical(repaired, native)
                self.assertEqual(cache.disk_hits, 0)
                cache.close()
                REPORT['checks'].append({'real_umt5_disk_bitexact': True, 'low_memory': low_memory,
                    'dtype': str(native.dtype), 'corrupt_cache_recomputed': True})

    def test_tensor_store_bounds(self):
        store = TensorStore(cpu_bytes=16)
        for index in range(30):
            store.put(str(index), torch.tensor([index, index], dtype=torch.float32))
            self.assertLessEqual(store.cpu_size, 16)
        self.assertEqual(len(store.entries), 2)

    def test_meta_conditioning_fails_before_copy_or_cache_write(self):
        store = TensorStore()
        with self.assertRaisesRegex(RuntimeError, 'meta tensor without data'):
            store.put('invalid', torch.empty((2,), device='meta'))
        store.put('valid', torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, 'real CPU/CUDA execution device'):
            store.get('valid', 'meta', torch.float32)
        pipeline = make_pipeline()
        with tempfile.TemporaryDirectory(prefix='vfx-meta-cache-') as directory:
            cache = ConditioningCache(pipeline, 'tiny-model', directory=directory).install()
            with self.assertRaisesRegex(RuntimeError, 'real CPU/CUDA execution device'):
                pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='meta')
            self.assertFalse(list(Path(directory).rglob('*.safetensors')))
            cache.close()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_real_offloaded_transformer_resident_vae_eager_lazy_prompt(self):
        from models.vace_skyreels.low_memory import install_offload
        from models.vace_skyreels.memory_manager import MemoryPlan
        device = torch.device('cuda:0')
        pipeline = make_pipeline(low_memory=True)
        pipeline.text_encoder.to(dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device=device)
            source = pipeline.transformer.state_dict()
            plan = MemoryPlan('sequential', str(device), 0, 4*1024**2, 4*1024**2,
                True, False, 'real mixed residency cache regression')
            weights = install_offload(pipeline, source, plan=plan)
            self.assertEqual(pipeline._execution_device, device)
            self.assertTrue(all(p.device.type == 'meta' for p in pipeline.transformer.parameters()))
            self.assertTrue(all(p.device.type == 'cuda' for p in pipeline.vae.parameters()))
            try:
                with tempfile.TemporaryDirectory(prefix='vfx-real-offload-prompt-') as directory:
                    cache = ConditioningCache(pipeline, 'tiny-mixed-model', directory=directory,
                        gpu_bytes=8*1024**2).install()
                    # Omit device on purpose: this was the failing production
                    # path when generic Diffusers discovery selected meta.
                    actual = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16)
                    self.assertEqual(actual.device, device)
                    self.assert_identical(actual, expected)
                    before = cache.store.d2h_bytes
                    self.assert_identical(pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16), expected)
                    self.assertEqual(cache.store.d2h_bytes, before)
                    cache.close()
                    encoder = pipeline.text_encoder
                    pipeline.text_encoder = None
                    loads = []
                    def ensure_encoder():
                        loads.append(1)
                        pipeline.text_encoder = encoder
                    cache = ConditioningCache(pipeline, 'tiny-mixed-model', directory=directory,
                        gpu_bytes=8*1024**2, ensure_encoder=ensure_encoder).install()
                    disk = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16)
                    self.assertEqual(disk.device, device)
                    self.assert_identical(disk, expected)
                    self.assertFalse(loads)
                    self.assertEqual(cache.disk_hits, 1)
                    missed = pipeline._get_t5_prompt_embeds('blue video', max_sequence_length=16)
                    self.assertEqual(len(loads), 1)
                    self.assertEqual(missed.device, device)
                    self.assertTrue(torch.isfinite(missed).all())
                    cache.close()
                    REPORT['checks'].append({'real_accelerate_meta_transformer_resident_vae': True,
                        'default_execution_device': str(pipeline._execution_device),
                        'eager_prompt_bitexact': True, 'lazy_disk_prompt_bitexact': True,
                        'lazy_cold_prompt_loads_encoder': True})
            finally:
                weights.close()

    def test_source_aspect_and_unknown_calls_never_reuse_stale_latents(self):
        pipeline = make_pipeline()
        ref = Image.new('RGB', (16, 32), (80, 190, 30))
        video = [Image.new('RGB', (32, 32), (40, 90, 140))]
        args = dict(video=video, reference_images=[ref], batch_size=1, height=32, width=32,
            num_frames=1, dtype=torch.float32, device='cpu')
        with torch.inference_mode():
            cache = ConditioningCache(pipeline, 'tiny-model').install()
            prepared = pipeline.preprocess_conditions(**args)
            pipeline.prepare_video_latents(*prepared, device='cpu')
            # Native preprocessing preserves input aspect ratio while requested
            # width/height stay fixed: the reference canvas changes shape too.
            args['video'] = [Image.new('RGB', (32, 16), (40, 90, 140))]
            changed_inputs = pipeline.preprocess_conditions(**args)
            changed = pipeline.prepare_video_latents(*changed_inputs, device='cpu')
            self.assertEqual(cache.vae_hits, 0)
            # An unsupported reference form follows native validation. A direct
            # later encode cannot accidentally inherit keys from the last success.
            args['reference_images'] = [[None]]
            with self.assertRaises(ValueError):
                pipeline.preprocess_conditions(**args)
            unknown_inputs = (changed_inputs[0].clone().add_(0.125), changed_inputs[1], changed_inputs[2])
            unknown = pipeline.prepare_video_latents(*unknown_inputs, device='cpu')
            self.assertEqual(cache.vae_hits, 0)
            cache.close()
            self.assert_identical(unknown, pipeline.prepare_video_latents(*unknown_inputs, device='cpu'))
            args['reference_images'] = [ref]
            native_inputs = pipeline.preprocess_conditions(**args)
            self.assert_identical(changed, pipeline.prepare_video_latents(*native_inputs, device='cpu'))
            REPORT['checks'].append({'reference_canvas_shape_invalidates': True,
                'native_fallback_clears_semantic_keys': True})

    def test_zero_conditioning_and_lazy_text_encoder(self):
        pipeline = make_pipeline(low_memory=True)
        args = dict(video=None, mask=None, reference_images=None, batch_size=1,
            height=32, width=32, num_frames=1, dtype=torch.float32, device='cpu')
        with torch.inference_mode(), tempfile.TemporaryDirectory(prefix='vfx-prompt-lazy-') as directory:
            cache = ConditioningCache(pipeline, 'tiny-model', directory=directory).install()
            inputs = pipeline.preprocess_conditions(**args)
            first = pipeline.prepare_video_latents(*inputs, device='cpu')
            self.assertEqual(cache.vae_hits, 1, 'two exact-zero branches share one VAE encode')
            expected = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='cpu')
            cache.close()
            original_encoder = pipeline.text_encoder
            pipeline.text_encoder = None
            loads = []
            def ensure():
                loads.append(1)
                pipeline.text_encoder = original_encoder
            cache = ConditioningCache(pipeline, 'tiny-model', directory=directory,
                ensure_encoder=ensure).install()
            actual = pipeline._get_t5_prompt_embeds('red video', max_sequence_length=16, device='cpu')
            self.assert_identical(actual, expected)
            self.assertFalse(loads, 'LowMemory disk cache hit must not load UMT5 weights')
            missing = pipeline._get_t5_prompt_embeds('blue video', max_sequence_length=16, device='cpu')
            self.assertEqual(len(loads), 1)
            self.assertEqual(missing.dtype, torch.float16)
            cache.close()
            native_inputs = pipeline.preprocess_conditions(**args)
            self.assert_identical(first, pipeline.prepare_video_latents(*native_inputs, device='cpu'))
            REPORT['checks'].append({'zero_conditioning_shared_exactly': True,
                'lazy_encoder_disk_hit_no_model_load': True, 'lazy_encoder_miss_loads_real_umt5': True})

    def test_native_tiny_end_to_end_generation_bitexact(self):
        pipeline = make_pipeline()
        pipeline.set_progress_bar_config(disable=True)
        args = dict(prompt='red video', video=[Image.new('RGB', (32, 32), (40, 90, 140))]*5,
            mask=[Image.new('RGB', (32, 32), (255, 255, 255))]*5,
            reference_images=[Image.new('RGB', (16, 32), (80, 190, 30))],
            height=32, width=32, num_frames=5, num_inference_steps=2, guidance_scale=1.0,
            max_sequence_length=16, output_type='pt')
        with torch.inference_mode():
            def run():
                return pipeline(**args, generator=torch.Generator('cpu').manual_seed(99)).frames
            native = run()
            cache = ConditioningCache(pipeline, 'tiny-full-native').install()
            first = run()
            second = run()
            self.assert_identical(first, native)
            self.assert_identical(second, native)
            self.assertGreaterEqual(cache.vae_hits, 3)
            cache.close()
            REPORT['checks'].append({'native_tiny_pipeline_end_to_end_bitexact': True,
                'steps': 2, 'frames': 5, 'size': [32, 32]})

    def test_persistent_vae_fresh_session_and_changed_control(self):
        pipeline = make_pipeline()
        args = dict(video=[Image.new('RGB', (32, 32), (20, 50, 110))]*5, mask=None,
            reference_images=[Image.new('RGB', (16, 32), (80, 190, 30))], batch_size=1,
            height=32, width=32, num_frames=5, dtype=torch.float32, device='cpu')
        with tempfile.TemporaryDirectory(prefix='vfx-vae-disk-') as directory, torch.inference_mode():
            actual_encode = pipeline.vae.encode
            calls = []
            def counted(*args, **kwargs):
                calls.append(1)
                return actual_encode(*args, **kwargs)
            pipeline.vae.encode = counted
            cache = ConditioningCache(pipeline, 'tiny-disk-model', directory=directory).install()
            first_inputs = pipeline.preprocess_conditions(**args)
            first = pipeline.prepare_video_latents(*first_inputs, device='cpu')
            self.assertEqual(len(calls), 3)
            cache.close()
            calls.clear()
            cache = ConditioningCache(pipeline, 'tiny-disk-model', directory=directory).install()
            fresh_inputs = pipeline.preprocess_conditions(**args)
            fresh = pipeline.prepare_video_latents(*fresh_inputs, device='cpu')
            self.assertFalse(calls, 'fresh session should load exact VAE posterior files')
            self.assertEqual(cache.vae_disk_hits, 3)
            self.assert_identical(fresh, first)
            cache.close()
            calls.clear()
            cache = ConditioningCache(pipeline, 'tiny-disk-model', directory=directory).install()
            args['video'] = [Image.new('RGB', (32, 32), (120, 70, 30))]*5
            changed_inputs = pipeline.preprocess_conditions(**args)
            changed = pipeline.prepare_video_latents(*changed_inputs, device='cpu')
            self.assertEqual(len(calls), 1, 'changed control recomputes reactive branch only')
            self.assertEqual(cache.vae_disk_hits, 2, 'zero inactive and unchanged reference survive new session')
            cache.close()
            self.assert_identical(changed, pipeline.prepare_video_latents(*changed_inputs, device='cpu'))
            for path in Path(directory).rglob('vae-v1/*.safetensors'):
                path.write_bytes(b'invalid posterior')
            calls.clear()
            cache = ConditioningCache(pipeline, 'tiny-disk-model', directory=directory).install()
            repaired_inputs = pipeline.preprocess_conditions(**args)
            repaired = pipeline.prepare_video_latents(*repaired_inputs, device='cpu')
            self.assertEqual(len(calls), 3)
            self.assertEqual(cache.vae_disk_hits, 0)
            self.assert_identical(repaired, changed)
            cache.close()
            REPORT['checks'].append({'persistent_real_vae_bitexact': True,
                'fresh_session_vae_encode_calls': 0, 'changed_control_vae_encode_calls': 1,
                'unchanged_zero_and_reference_disk_hits': 2, 'corrupt_posterior_recomputed': True})


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeConditioningChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    REPORT['success'] = result.wasSuccessful()
    REPORT['tests_run'] = result.testsRun
    print(json.dumps(REPORT, indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)

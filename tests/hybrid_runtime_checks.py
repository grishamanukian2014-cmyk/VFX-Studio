"""Real tiny WanVACE CPU-text/GPU-resident versus sequential execution check.

No pretrained weights are loaded. This proves execution/cache placement
semantics for the installed runtime, not 14B quality or large-GPU throughput.
"""
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from accelerate import init_empty_weights
from diffusers import WanVACETransformer3DModel
from PIL import Image
from safetensors.torch import save_file

from conditioning_runtime_checks import make_pipeline
from models.vace_skyreels.low_memory import install_offload
from models.vace_skyreels.memory_manager import MemoryPlan, load_resident_weights
from models.vace_skyreels.streamed_weights import StreamedSafetensors


def compute_dtypes(transformer):
    """Match the real adapter's half compute with explicit FP32 exceptions."""
    transformer.to(dtype=torch.float16)
    for name, module in transformer.named_modules():
        if any(part in name.split('.') for part in transformer._keep_in_fp32_modules):
            module.to(dtype=torch.float32)
    for name, parameter in transformer.named_parameters():
        if 'scale_shift_table' in name:
            parameter.data = parameter.data.to(dtype=torch.float32)
    return transformer


class TransferCounts(TorchDispatchMode):
    """Count actual ATen copy calls by their source/destination devices."""
    def __init__(self):
        super().__init__()
        self.transfers = {'h2d_copies': 0, 'h2d_bytes': 0, 'd2h_copies': 0, 'd2h_bytes': 0}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        source = None
        if func is torch.ops.aten._to_copy.default:
            source = args[0]
        elif func is torch.ops.aten.copy_.default:
            source = args[1]
        if source is not None and isinstance(result, torch.Tensor):
            direction = ('h2d' if source.device.type == 'cpu' and result.device.type == 'cuda' else
                         'd2h' if source.device.type == 'cuda' and result.device.type == 'cpu' else None)
            if direction:
                self.transfers[direction+'_copies'] += 1
                self.transfers[direction+'_bytes'] += result.numel()*result.element_size()
        return result


def run(pipeline):
    pipeline.set_progress_bar_config(disable=True)
    args = dict(prompt='red video', negative_prompt='blue video',
        video=[Image.new('RGB', (32, 32), (40, 90, 140))]*5,
        mask=[Image.new('RGB', (32, 32), (255, 255, 255))]*5,
        reference_images=[Image.new('RGB', (16, 32), (80, 190, 30))],
        height=32, width=32, num_frames=5, num_inference_steps=2, guidance_scale=2.0,
        max_sequence_length=16, output_type='pt')
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), TransferCounts() as copies, \
         patch('torch.cuda.empty_cache', wraps=torch.cuda.empty_cache) as empty_call:
        result = pipeline(**args, generator=torch.Generator('cpu').manual_seed(99)).frames
    torch.cuda.synchronize()
    stats = {**copies.transfers, 'seconds': time.perf_counter()-start,
        'empty_cache_calls': empty_call.call_count,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'peak_increment_bytes': torch.cuda.max_memory_allocated()-before}
    assert torch.isfinite(result).all()
    return result.cpu(), stats


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('The opt-in hybrid execution check requires CUDA')
    device = torch.device('cuda:0')
    report = {'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'fixture': 'Random tiny WanVACE/UMT5/WanVAE, 32x32,5frames,2steps,CFG2',
        'full_14b_hybrid_on_powerful_gpu': 'UNKNOWN: hardware unavailable'}
    with tempfile.TemporaryDirectory(prefix='vfx-hybrid-') as temporary:
        sequential = make_pipeline(low_memory=True)
        sequential.text_encoder.to(dtype=torch.bfloat16)
        compute_dtypes(sequential.transformer)
        path = Path(temporary)/'tiny.safetensors'
        save_file(sequential.transformer.state_dict(), path)
        source = StreamedSafetensors(path, lambda values: values)
        config = sequential.transformer.config
        plan = MemoryPlan('sequential', str(device), 0, 0, 0, False, False, 'tiny fixture')
        cache = install_offload(sequential, source, plan=plan)
        reference, report['sequential'] = run(sequential)
        report['sequential']['weight_cache'] = cache.snapshot()
        assert all(p.device.type == 'meta' for p in sequential.transformer.parameters())
        assert all(p.device.type == 'cpu' for p in sequential.text_encoder.parameters())
        assert report['sequential']['empty_cache_calls'] == 0
        cache.close()
        del cache, sequential
        gc.collect()

        mixed = make_pipeline(low_memory=True)
        mixed.text_encoder.to(dtype=torch.bfloat16)
        compute_dtypes(mixed.transformer)
        plan = MemoryPlan('sequential', str(device), 0, 0, 0, True, False, 'resident VAE, meta transformer')
        cache = install_offload(mixed, source, plan=plan)
        assert mixed._execution_device == device, 'Resident VAE must not hide the streamed transformer execution GPU'
        mixed_actual, report['streamed_transformer_resident_vae'] = run(mixed)
        torch.testing.assert_close(mixed_actual, reference, rtol=0, atol=0)
        assert all(p.device.type == 'meta' for p in mixed.transformer.parameters())
        assert all(p.device.type == 'cuda' for p in mixed.vae.parameters())
        cache.close()
        del cache, mixed, mixed_actual
        gc.collect()

        hybrid = make_pipeline(low_memory=True)
        hybrid._vfx_execution_device = device
        hybrid.text_encoder.to(dtype=torch.bfloat16)
        with init_empty_weights():
            transformer = WanVACETransformer3DModel.from_config(config)
        hybrid.transformer = compute_dtypes(transformer)
        del transformer
        report['resident_weight_load_bytes'] = load_resident_weights(hybrid.transformer, source, device)
        hybrid.vae.to(device)
        hybrid.vae.enable_tiling(tile_sample_min_height=128, tile_sample_min_width=128,
            tile_sample_stride_height=96, tile_sample_stride_width=96)
        hybrid.vae.enable_slicing()
        for model in (hybrid.transformer, hybrid.vae, hybrid.text_encoder):
            model.eval().requires_grad_(False)
        pointers = [p.data_ptr() for p in hybrid.transformer.parameters()]
        for index in range(2):
            actual, stats = run(hybrid)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            assert pointers == [p.data_ptr() for p in hybrid.transformer.parameters()]
            assert all(p.device.type == 'cuda' for p in hybrid.transformer.parameters())
            assert all(p.device.type == 'cuda' for p in hybrid.vae.parameters())
            assert all(p.device.type == 'cpu' for p in hybrid.text_encoder.parameters())
            assert hybrid.text_encoder.dtype == torch.bfloat16
            assert not any(hasattr(module, '_hf_hook') for model in
                (hybrid.transformer, hybrid.vae, hybrid.text_encoder) for module in model.modules())
            assert stats['empty_cache_calls'] == 0
            assert stats['peak_allocated_bytes'] < 128*1024**2
            report['hybrid_'+str(index+1)] = stats
        assert report['hybrid_1']['h2d_copies'] < report['sequential']['h2d_copies'], report
        assert report['hybrid_1']['h2d_bytes'] < report['sequential']['h2d_bytes'], report
        report['outputs_bit_exact'] = True
        report['transformer_pointers_unchanged_across_calls'] = True
        report['umt5_stays_on_cpu_bf16'] = True
    print(json.dumps(report, indent=2))
    if len(sys.argv) == 3 and sys.argv[1] == '--report':
        destination = Path(sys.argv[2])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__': main()

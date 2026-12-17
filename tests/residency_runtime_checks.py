"""Opt-in real Torch/Accelerate CPU/CUDA cache validation and microbenchmark.

This compares an immutable tiny checkpoint using identical inputs and kernels;
it is not a claim about 14B video quality or inference speed.
"""
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
import copy
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from accelerate import cpu_offload, init_empty_weights
from safetensors.torch import save_file
from models.vace_skyreels.memory_manager import CachedWeights, MemoryPlan, load_resident_weights
from models.vace_skyreels.streamed_weights import StreamedSafetensors


def main():
    torch.set_num_threads(2)
    torch.manual_seed(88)
    report = {'torch': torch.__version__, 'cuda': torch.version.cuda,
              'fixture': '3 Linear layers, immutable weights; no VACE weights loaded'}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'weights.safetensors'
        reference = torch.nn.Sequential(torch.nn.Linear(64,128), torch.nn.SiLU(),
            torch.nn.Linear(128,128), torch.nn.SiLU(), torch.nn.Linear(128,64)).half().eval()
        save_file(reference.state_dict(), path)
        source = StreamedSafetensors(path, lambda entries: entries)
        dtypes = {key: value.dtype for key, value in reference.named_parameters()}
        total_bytes = sum(value.numel()*value.element_size() for value in reference.parameters())
        cpu_cache = CachedWeights(source, dtypes, device='cpu', ram_budget_bytes=total_bytes//3)
        for _ in range(4):
            for key in dtypes:
                torch.testing.assert_close(cpu_cache[key], reference.state_dict()[key], rtol=0, atol=0)
        assert cpu_cache.snapshot()['ram_hits'] > 0  # Scan-resistant prefix survives a larger scan.
        assert cpu_cache.snapshot()['ram_cache_bytes'] <= total_bytes//3
        before = cpu_cache.snapshot()['source_reads']
        cpu_cache.trim(ram_budget_bytes=0)
        cpu_cache[next(iter(dtypes))]
        assert cpu_cache.snapshot()['source_reads'] == before+1
        report['cpu_cache'] = cpu_cache.snapshot()
        cpu_cache.close()
        try: cpu_cache[next(iter(dtypes))]
        except RuntimeError: pass
        else: raise AssertionError('Closed cache accepted a request')

        pressure_cache = CachedWeights(source, dtypes, device='cpu', ram_budget_bytes=total_bytes)
        first = next(iter(dtypes))
        pressure_cache[first]
        pressure_cache._ram_check_time = 0
        with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=1024**3)):
            pressure_cache[first]
        assert pressure_cache.snapshot()['ram_cache_bytes'] == 0
        assert pressure_cache.snapshot()['ram_pressure_latched']
        reads = pressure_cache.snapshot()['source_reads']
        pressure_cache[first]
        assert pressure_cache.snapshot()['source_reads'] == reads+1
        assert pressure_cache.snapshot()['ram_cache_bytes'] == 0
        pressure_cache.close()
        report['ram_pressure_no_refill_thrashing'] = 'passed'

        # The worker's limit concerns total resident RAM, not cache bytes alone.
        # Even ample system RAM must not allow admission beyond worker headroom.
        from models.vace_skyreels.memory_manager import MIB, GIB
        with patch.dict('os.environ', {'VFX_RAM_LIMIT_BYTES': str(4*MIB)}):
            limited_cache = CachedWeights(source, dtypes, device='cpu', ram_budget_bytes=total_bytes)
        limited_cache[first]
        limited_cache._ram_check_time = 0
        with patch('psutil.virtual_memory', return_value=SimpleNamespace(available=16*GIB)), \
             patch('psutil.Process', return_value=SimpleNamespace(
                 memory_info=lambda: SimpleNamespace(rss=4*MIB-1024))):
            limited_cache[first]
        assert limited_cache.snapshot()['ram_cache_bytes'] == 0
        assert limited_cache.snapshot()['ram_pressure_latched']
        limited_cache.close()
        report['worker_ram_limit_headroom'] = 'passed'

        if not torch.cuda.is_available():
            report['cuda_tests'] = 'SKIPPED: CUDA unavailable'
        else:
            device = torch.device('cuda:0')
            x = torch.randn(4,64, device=device, dtype=torch.float16)
            with torch.inference_mode():
                expected = reference.to(device)(x)
            reference.cpu()
            def empty_model():
                with init_empty_weights():
                    return torch.nn.Sequential(torch.nn.Linear(64,128), torch.nn.SiLU(),
                        torch.nn.Linear(128,128), torch.nn.SiLU(), torch.nn.Linear(128,64)).half().eval()
            from models.vace_skyreels.offload_hooks import optimize_offload_hooks
            def benchmark(weights, count=12, optimize=False):
                model = empty_model()
                cpu_offload(model, execution_device=device, state_dict=weights)
                replacements = optimize_offload_hooks(model) if optimize else 0
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                with torch.inference_mode(), patch('torch.cuda.empty_cache', wraps=torch.cuda.empty_cache) as empty_call:
                    for _ in range(count):
                        result = model(x)
                        torch.testing.assert_close(result, expected, rtol=0, atol=0)
                        assert all(p.device.type == 'meta' for p in model.parameters())
                torch.cuda.synchronize()
                result = {'seconds': time.perf_counter()-start,
                          'peak_allocated': torch.cuda.max_memory_allocated(),
                          'peak_reserved': torch.cuda.max_memory_reserved(),
                          'empty_cache_calls': empty_call.call_count,
                          'scoped_offload_hooks': replacements,
                          'outputs_bit_exact': True, 'calls': count}
                del model
                gc.collect()
                return result
            report['baseline'] = benchmark(source)
            report['scoped_hooks_without_weight_cache'] = benchmark(source, optimize=True)
            assert report['baseline']['empty_cache_calls'] == len(source)*12
            assert report['scoped_hooks_without_weight_cache']['empty_cache_calls'] == 0
            cache = CachedWeights(source, dtypes, device=device,
                ram_budget_bytes=total_bytes, gpu_budget_bytes=total_bytes,
                prefetch=True, prefetch_order=tuple(dtypes), activation_reserve_bytes=256*1024**2)
            report['cached'] = benchmark(cache, optimize=True)
            assert report['cached']['empty_cache_calls'] == 0
            assert cache.snapshot()['gpu_hits'] > 0
            assert cache.snapshot()['prefetch_submitted'] > 0
            assert cache.snapshot()['gpu_cache_bytes'] <= total_bytes
            assert cache.snapshot()['source_reads'] == len(source)
            report['cache_statistics'] = cache.snapshot()
            baseline = torch.cuda.memory_allocated()
            cache.close()
            torch.cuda.synchronize()
            gc.collect()
            after = torch.cuda.memory_allocated()
            assert after <= baseline-total_bytes
            report['gpu_cache_release'] = {'before': baseline, 'after': after,
                                           'released_bytes': baseline-after}
            mixed = dict(dtypes)
            mixed['0.bias'] = torch.float32
            mixed_cache = CachedWeights(source, mixed, device=device, gpu_budget_bytes=total_bytes+1024)
            value = mixed_cache['0.bias']
            assert value.dtype == torch.float32 and value.device.type == 'cuda'
            torch.testing.assert_close(value.cpu(), reference[0].bias.float(), rtol=0, atol=0)
            del value
            mixed_cache.close()
            report['fp32_parameter_exception'] = 'passed'

            budget_cache = CachedWeights(source, dtypes, device=device,
                gpu_budget_bytes=total_bytes, activation_reserve_bytes=256*MIB)
            budget_cache[first]
            # Allocator-owned free blocks can satisfy later native allocations:
            # they must not trigger cache eviction based on driver free alone.
            with patch('torch.cuda.mem_get_info', return_value=(0, GIB)) as free_call, \
                 patch('torch.cuda.memory_reserved', return_value=512*MIB), \
                 patch('torch.cuda.memory_allocated', return_value=128*MIB):
                budget_cache.relieve_pressure(force=True)
                held = budget_cache.snapshot()['gpu_cache_bytes']
                assert held > 0
                budget_cache.relieve_pressure()
                assert free_call.call_count == 1  # Pressure checks are throttled.
            # Real pressure releases references; no copied replacement RAM data.
            with patch('torch.cuda.mem_get_info', return_value=(0, GIB)), \
                 patch('torch.cuda.memory_reserved', return_value=128*MIB), \
                 patch('torch.cuda.memory_allocated', return_value=128*MIB):
                budget_cache.relieve_pressure(force=True)
            assert budget_cache.snapshot()['gpu_cache_bytes'] == 0
            assert budget_cache.snapshot()['ram_cache_bytes'] == 0
            budget_cache.close()
            report['gpu_pressure_respects_allocator_headroom'] = 'passed'

            pin_cache = CachedWeights(source, dtypes, device=device,
                ram_budget_bytes=total_bytes, gpu_budget_bytes=total_bytes,
                prefetch=True, activation_reserve_bytes=256*MIB)
            cpu = pin_cache._cpu_value(first)
            with patch.object(torch.Tensor, 'pin_memory', side_effect=RuntimeError('test host pin allocation failure')):
                entry = pin_cache._gpu_value(first, cpu, asynchronous=True)
            assert entry is not None and entry[1] is None
            torch.testing.assert_close(entry[0].cpu(), cpu, rtol=0, atol=0)
            assert pin_cache.snapshot()['prefetch_pin_failures'] == 1
            del entry, cpu
            pin_cache.close()
            report['pin_memory_failure_falls_back_to_native_h2d'] = 'passed'

            resident = empty_model()
            resident.register_buffer('rotary_fixture', torch.arange(8, dtype=torch.float32), persistent=False)
            transferred = load_resident_weights(resident, source, device)
            assert transferred == total_bytes
            assert all(p.device.type == 'cuda' for p in resident.parameters())
            assert resident.rotary_fixture.device.type == 'cuda'
            with torch.inference_mode():
                torch.testing.assert_close(resident(x), expected, rtol=0, atol=0)
            assert not hasattr(resident, '_hf_hook')
            del resident
            report['bounded_meta_to_gpu_loading'] = {'transferred_bytes': transferred,
                'outputs_bit_exact': True, 'nonpersistent_buffers_on_cuda': True}

            # The scoped hook substitution is deliberately version-gated.
            untouched = empty_model()
            cpu_offload(untouched, execution_device=device, state_dict=source)
            hooks_before = [getattr(m, '_hf_hook', None) for m in untouched.modules()]
            with patch('accelerate.__version__', '99.0.0'):
                assert optimize_offload_hooks(untouched) == 0
            assert hooks_before == [getattr(m, '_hf_hook', None) for m in untouched.modules()]
            del untouched
            report['unknown_accelerate_version_uses_standard_hooks'] = 'passed'

            class Buffered(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.linear = torch.nn.Linear(64, 64).half()
                    self.register_buffer('offset', torch.randn(64).half())
                def forward(self, value): return self.linear(value)+self.offset
            buffered = Buffered().eval()
            buffered_weights = {name: value.clone() for name, value in buffered.state_dict().items()}
            with torch.inference_mode():
                buffered_expected = buffered.to(device)(x).cpu()
            buffered.cpu()
            cpu_offload(buffered, execution_device=device, state_dict=buffered_weights, offload_buffers=True)
            assert optimize_offload_hooks(buffered) > 0
            with torch.inference_mode():
                actual = buffered(x.cpu())
            assert actual.device.type == 'cpu'  # Root io_same_device hook retained.
            torch.testing.assert_close(actual, buffered_expected, rtol=0, atol=0)
            assert all(p.device.type == 'meta' for p in buffered.parameters())
            assert buffered.offset.device.type == 'meta'
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(buffered, recurse=True)
            assert all(p.device.type == 'cpu' for p in buffered.parameters())
            assert buffered.offset.device.type == 'cpu'
            assert not any(hasattr(m, '_hf_hook') for m in buffered.modules())
            del buffered, buffered_weights, actual, buffered_expected
            report['scoped_hooks_buffers_io_and_detach_lifecycle'] = 'passed'

            # Actual AutoencoderKLWan API, tiny randomly initialized fixture:
            # compare real encode/decode with sequential versus resident VAE.
            from diffusers import AutoencoderKLWan
            from models.vace_skyreels.low_memory import install_offload
            vae = AutoencoderKLWan(base_dim=8, dim_mult=[1, 2], z_dim=4,
                                   num_res_blocks=1, temperal_downsample=[False]).eval()
            video = torch.randn(1, 3, 1, 16, 16, device=device, dtype=torch.float32)
            samples = []
            for resident in (False, True):
                pipeline = SimpleNamespace(transformer=empty_model(), vae=copy.deepcopy(vae),
                    text_encoder=None)  # Lazy UMT5 is loaded on demand by the adapter.
                plan = MemoryPlan('sequential', str(device), 256*1024**2,
                    total_bytes, total_bytes if resident else 0, resident, False, 'tiny VAE fixture')
                weights = install_offload(pipeline, source, plan=plan)
                with torch.inference_mode():
                    latent = pipeline.vae.encode(video).latent_dist.mode()
                    decoded = pipeline.vae.decode(latent).sample
                    torch.testing.assert_close(pipeline.vae.decode(latent).sample, decoded, rtol=0, atol=0)
                    samples.append((latent.cpu(), decoded.cpu()))
                assert all(p.device.type == ('cuda' if resident else 'meta')
                           for p in pipeline.vae.parameters())
                weights.close()
                del pipeline, latent, decoded
            torch.testing.assert_close(samples[0][0], samples[1][0], rtol=0, atol=0)
            torch.testing.assert_close(samples[0][1], samples[1][1], rtol=0, atol=0)
            report['wan_vae_resident_vs_sequential'] = {'encode_bit_exact': True,
                'decode_bit_exact': True, 'repeated_decode_bit_exact': True,
                'fixture': 'Random tiny AutoencoderKLWan, not pretrained video quality'}
            del vae, video, samples

        changed = CachedWeights(source, dtypes, device='cpu', ram_budget_bytes=total_bytes)
        key = next(iter(dtypes))
        changed[key]
        payload = path.read_bytes()
        path.write_bytes(payload+b'x')
        try: changed[key]
        except ValueError: pass
        else: raise AssertionError('Cached weight concealed a changed checkpoint')
        changed.close()
        report['checkpoint_changed_invalidation'] = 'passed'
    print(json.dumps(report, indent=2))
    if len(sys.argv) == 3 and sys.argv[1] == '--report':
        destination = Path(sys.argv[2])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__': main()

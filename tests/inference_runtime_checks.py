"""Opt-in checks in the ML runtime; excluded from lightweight app test discovery."""
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import torch
from safetensors.torch import save_file, load_file
from accelerate import init_empty_weights, cpu_offload
from models.vace_skyreels.streamed_weights import StreamedSafetensors
from models.vace_skyreels.low_memory import LowMemoryWanVACEPipeline
from diffusers import WanVACEPipeline
from transformers import UMT5Config, UMT5EncoderModel, BatchEncoding


def main():
    torch.set_num_threads(4)
    torch.manual_seed(7)
    report = {}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'tiny.safetensors'
        model = torch.nn.Sequential(torch.nn.Linear(8,16), torch.nn.SiLU(), torch.nn.Linear(16,8)).half().eval()
        save_file(model.state_dict(), path)
        weights = StreamedSafetensors(path, lambda d: d)
        expected = load_file(path)
        assert set(weights) == set(expected)
        assert all(torch.equal(weights[k], v) for k,v in expected.items())
        x = torch.randn(2,8, device='cuda', dtype=torch.float16)
        with torch.inference_mode():
            reference = model.cuda()(x)
            model.cpu()
            with init_empty_weights():
                streamed = torch.nn.Sequential(torch.nn.Linear(8,16), torch.nn.SiLU(), torch.nn.Linear(16,8)).half().eval()
            cpu_offload(streamed, execution_device=torch.device('cuda:0'), state_dict=weights)
            for _ in range(2):
                torch.testing.assert_close(streamed(x), reference, rtol=0, atol=0)
                assert all(p.device.type == 'meta' for p in streamed.parameters())
        truncated = Path(temp)/'bad.safetensors'
        truncated.write_bytes(path.read_bytes()[:-1])
        try: StreamedSafetensors(truncated, lambda d:d)
        except ValueError: pass
        else: raise AssertionError('Truncated checkpoint accepted')
        report['streamed_weights_and_repeated_offload'] = 'passed'
        del expected  # Release safetensors' Windows mapping before deleting the fixture.

    class Tokenizer:
        def __call__(self, prompts, padding, max_length, **kwargs):
            lengths = [min(len(p.split())+1, max_length) for p in prompts]
            size = max_length if padding == 'max_length' else max(lengths)
            ids = torch.zeros(len(prompts), size, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, length in enumerate(lengths):
                ids[row,:length] = torch.arange(1,length+1)
                mask[row,:length] = 1
            return BatchEncoding({'input_ids':ids, 'attention_mask':mask})
    pipe = LowMemoryWanVACEPipeline.__new__(LowMemoryWanVACEPipeline)
    object.__setattr__(pipe, 'tokenizer', Tokenizer())
    encoder = UMT5EncoderModel(UMT5Config(vocab_size=64,d_model=32,d_kv=8,d_ff=64,
        num_layers=2,num_heads=4,dropout_rate=0)).eval()
    object.__setattr__(pipe, 'text_encoder', encoder)
    from types import SimpleNamespace
    object.__setattr__(pipe, 'transformer', SimpleNamespace(dtype=torch.float32))
    with torch.inference_mode():
        args = dict(prompt=['short prompt', 'slightly longer prompt for testing'], num_videos_per_prompt=1,
                    max_sequence_length=24, device=torch.device('cpu'))
        for dtype in (torch.float32, torch.bfloat16):
            encoder.to(dtype)
            reference = WanVACEPipeline._get_t5_prompt_embeds(pipe, **args, dtype=torch.float32)
            actual = pipe._get_t5_prompt_embeds(**args)
            torch.testing.assert_close(actual, reference, atol=.02 if dtype==torch.bfloat16 else 1e-5, rtol=.02 if dtype==torch.bfloat16 else 1e-5)
            report['trimmed_text_padding_'+str(dtype)] = float((actual-reference).abs().max())

    with torch.inference_mode():
        q = torch.randn(1,4,128,128, device='cuda', dtype=torch.float16)
        try:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
                out = torch.nn.functional.scaled_dot_product_attention(q,q,q)
            assert torch.isfinite(out).all()
            report['efficient_attention'] = 'supported'
        except RuntimeError as exc:
            report['efficient_attention'] = str(exc)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            torch.nn.functional.scaled_dot_product_attention(q,q,q)
        report['default_attention_ops'] = [e.key for e in prof.key_averages() if 'attention' in e.key]
    print(json.dumps(report, indent=2))

if __name__ == '__main__': main()

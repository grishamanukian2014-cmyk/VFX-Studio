"""Compare real local checkpoint headers against an empty official transformer."""
import argparse
import json
import math
from pathlib import Path
from core.configuration import EngineConfig, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'config/desktop.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = EngineConfig.read(args.config)
    config = settings.backends[settings.default_backend]['config']
    from models.vace_skyreels.checkpoint import inspect_header
    import torch
    import diffusers
    from accelerate import init_empty_weights
    from diffusers import WanVACETransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    transformer_config = json.loads((Path(config['components'])/'transformer/config.json').read_text())
    with init_empty_weights():
        skeleton = WanVACETransformer3DModel.from_config(transformer_config)
    expected = {name: list(value.shape) for name, value in skeleton.named_parameters()}
    files = []
    for path in sorted(Path(config['checkpoint']).parent.glob('*.safetensors')):
        header = inspect_header(path)
        mapped = convert_wan_transformer_to_diffusers(dict(header['shapes']))
        files.append({'path': str(path), 'file_bytes': path.stat().st_size, 'tensors': len(mapped),
            'exact_keys_and_shapes_match': mapped == expected,
            'missing': sorted(set(expected)-set(mapped)), 'unexpected': sorted(set(mapped)-set(expected)),
            'shape_mismatch': [k for k in mapped.keys() & expected.keys() if mapped[k] != expected[k]]})
    report = {'torch': torch.__version__, 'diffusers': diffusers.__version__, 'checkpoints': files,
        'parameters': sum(math.prod(s) for s in expected.values()),
        'fp16_parameter_bytes_lower_bound': sum(math.prod(s) for s in expected.values())*2,
        'cuda_available': torch.cuda.is_available(), 'inference_test': 'NOT_RUN',
        'quality': 'UNKNOWN', 'note': 'Structural compatibility only. No full weight load, sampling or quality test.'}
    if torch.cuda.is_available():
        report.update(device=torch.cuda.get_device_name(), vram_total_bytes=torch.cuda.get_device_properties(0).total_memory,
            bf16_supported=torch.cuda.is_bf16_supported())
    save_json(args.output, report)
    print(json.dumps(report, indent=2))
    if not all(f['exact_keys_and_shapes_match'] for f in files): raise SystemExit(1)


if __name__ == '__main__': main()

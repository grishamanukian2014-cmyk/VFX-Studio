"""Dependency smoke test, explicitly NOT a test of downloaded merge quality."""
import json
import torch
import diffusers
from diffusers import WanVACETransformer3DModel, WanVACEPipeline
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

model = WanVACETransformer3DModel(num_attention_heads=2, attention_head_dim=16,
    in_channels=4, out_channels=4, text_dim=16, freq_dim=16, ffn_dim=64,
    num_layers=2, vace_layers=[0], vace_in_channels=12)
model.eval()
with torch.inference_mode():
    output = model(hidden_states=torch.zeros(1,4,1,4,4), timestep=torch.tensor([1]),
        encoder_hidden_states=torch.zeros(1,4,16), control_hidden_states=torch.zeros(1,12,1,4,4)).sample
assert tuple(output.shape)==(1,4,1,4,4)
assert torch.isfinite(output).all()
report={'torch':torch.__version__, 'diffusers':diffusers.__version__,
    'cuda_available':torch.cuda.is_available(),
    'test':'tiny random VACE forward on CPU; NOT target-model inference',
    'merge_validation':'PENDING'}
print(json.dumps(report,indent=2))
from pathlib import Path
Path(r'D:\AI\Logs\vfx-runtime-verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

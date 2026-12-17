"""Real upstream miniature forward; random weights test shapes, never quality.

Run with the separate H3 Python. The ordinary UI environment skips this module.
No network, pretrained weights, downloads or full-size models are used.
"""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


@unittest.skipUnless(importlib.util.find_spec('videox_fun'),'Separate native H3 runtime required')
class NativeH3Tests(unittest.TestCase):
    def test_control_only_avoids_invented_inpaint_and_reuses_packed_rows(self):
        """Only adapter routing is stubbed here; no inference/quality claim."""
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from core.model_adapter import Control,Frame,Video,GenerationRequest
        from models.minimax_h3.native import run_pipeline
        from videox_fun.pipeline.pipeline_minimax_h3 import MiniMaxH3Pipeline
        class Capture(torch.nn.Module):
            def forward(self,hidden_states,video_indices,control_rows=None,control_context_scale=0):
                return control_rows
        model=Capture()
        checks=[]
        def encode(*args):
            checks.append(torch.is_inference_mode_enabled())
            return torch.ones(4,96)
        def forbidden(*args): raise AssertionError('No mask was supplied')
        pipe=SimpleNamespace(transformer=model,encode_control_video=encode,encode_inpaint_condition=forbidden,
            align_control_rows_width=lambda rows:torch.nn.functional.pad(rows,(0,100)))
        def call(instance,**kwargs):
            first=model(hidden_states=torch.zeros(1,6,96),video_indices=torch.arange(6))
            second=model(hidden_states=torch.zeros(1,6,96),video_indices=torch.arange(6))
            self.assertEqual(first.data_ptr(),second.data_ptr())
            self.assertEqual(first[0,:2].count_nonzero().item(),0)
            self.assertEqual(first[0,2:,:96].sum().item(),384)
            self.assertEqual(first[:,:,96:].count_nonzero().item(),0)
            return SimpleNamespace(videos=[[]],audio=None,sampling_rate=48000)
        video=Video((Frame(32,32,bytes(32*32*3)),)*22,24)
        request=GenerationRequest('test',32,32,22,24,42,2,1,controls=(Control('depth',video),))
        with patch.object(MiniMaxH3Pipeline,'__call__',call),patch.object(torch,'Generator'):
            run_pipeline(pipe,request,None,{})
        self.assertEqual(checks,[True])
        self.assertEqual(len(model._forward_pre_hooks),0)

    def test_reference_prefix_and_union_control_forward(self):
        import torch
        from models.minimax_h3.native import pad_control_rows
        from videox_fun.models import MiniMaxH3ControlTransformer3DModel
        model = MiniMaxH3ControlTransformer3DModel(
            num_attention_heads=2,attention_head_dim=16,hidden_size=32,
            num_layers=2,num_refiner_layers=1,ffn_dim=64,text_dim=16,
            freq_dim=16,time_embed_hidden_dim=32,time_embed_dim=16,rope_freq_dim=2,
            control_blocks_places=[0],control_in_dim=49,control_apply_audio=False,
            inpaint_masked_pixel_mode='post_norm').eval()
        rows = pad_control_rows(torch.ones(4,196),6)
        self.assertEqual(tuple(rows.shape),(1,6,196))
        self.assertEqual(rows[0,:2].count_nonzero().item(),0)
        self.assertEqual(rows[0,2:].count_nonzero().item(),4*196)
        with self.assertRaises(RuntimeError): pad_control_rows(torch.ones(4,196),3)
        kwargs = dict(hidden_states=torch.randn(1,6,96),audio_hidden_states=torch.randn(1,2,32),
            encoder_hidden_states=torch.randn(1,2,16),timestep=torch.tensor([0.8]),
            timestep_indices=torch.zeros(10,dtype=torch.long),token_tags=torch.tensor([1,1,2,2,0,0,0,0,0,0]),
            position_ids=torch.zeros(10,3),text_indices=torch.tensor([0,1]),
            audio_indices=torch.tensor([2,3]),video_indices=torch.arange(4,10),return_dict=False)
        with torch.inference_mode():
            base = model(**kwargs)
            controlled = model(**kwargs,control_rows=rows)
        self.assertEqual(tuple(controlled[0].shape),(1,6,96))
        self.assertEqual(tuple(controlled[1].shape),(1,2,32))
        self.assertTrue(torch.isfinite(controlled[0]).all())
        # A fresh control branch has zero output gates, so it must reproduce base.
        torch.testing.assert_close(base[0],controlled[0])
        torch.testing.assert_close(base[1],controlled[1])


if __name__=='__main__': unittest.main()

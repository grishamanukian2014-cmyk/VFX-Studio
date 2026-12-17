"""Exact CPU head partition checks and optional real two-CUDA-device checks.

No checkpoints/downloads. Tiny randomly initialized Wan modules verify math,
not production VFX quality. CPU execution is not claimed as GPU parallelism.
"""
from functools import partial
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from models.vace_skyreels.parallel_attention import (environment_settings, head_ranges,
    reference_split_attention, _processor_for_dispatch)

try:
    import torch
except ImportError:
    torch=None


class ParallelPlacementTests(unittest.TestCase):
    def test_parallel_is_explicit_and_requires_a_reserved_local_group(self):
        self.assertIsNone(environment_settings({}))
        self.assertIsNone(environment_settings({'VFX_PARALLEL_ATTENTION':'0','VFX_ATTENTION_DEVICES':'bad'}))
        self.assertEqual(environment_settings({'VFX_PARALLEL_ATTENTION':'1','VFX_ATTENTION_DEVICES':'0,1'}),((0,1),1024))
        for settings in ({'VFX_PARALLEL_ATTENTION':'yes'},
                {'VFX_PARALLEL_ATTENTION':'1'},
                {'VFX_PARALLEL_ATTENTION':'1','VFX_ATTENTION_DEVICES':'1,0'},
                {'VFX_PARALLEL_ATTENTION':'1','VFX_ATTENTION_DEVICES':'0,0'},
                {'VFX_PARALLEL_ATTENTION':'1','VFX_ATTENTION_DEVICES':'0,1,2'},
                {'VFX_PARALLEL_ATTENTION':'1','VFX_ATTENTION_DEVICES':'0,1','VFX_PARALLEL_MIN_TOKENS':'0'}):
            with self.subTest(settings=settings),self.assertRaises(ValueError):environment_settings(settings)

    def test_partition_is_complete_and_rejects_indivisible_heads(self):
        self.assertEqual(head_ranges(40,4),((0,10),(10,20),(20,30),(30,40)))
        for heads,parts in ((40,3),(0,2),(40,0),(True,2),(40,True)):
            with self.subTest(heads=heads,parts=parts),self.assertRaises(ValueError):head_ranges(heads,parts)


@unittest.skipIf(torch is None,'Optional native inference runtime not installed')
class NativeCpuPartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        cls.dispatch=staticmethod(dispatch_attention_fn)
        torch.set_num_threads(2)

    def test_heads_equal_native_sdpa_with_shared_boolean_and_per_head_masks(self):
        torch.manual_seed(291)
        q=torch.randn(2,13,4,8);k=torch.randn(2,11,4,8);v=torch.randn(2,11,4,8)
        boolean=torch.rand(2,4,13,11)>.3;boolean[...,0]=True
        masks=[None,torch.zeros(13,11),boolean,boolean[:,0:1],torch.zeros(4,13,11)]
        with torch.inference_mode():
            for mask in masks:
                expected=self.dispatch(q,k,v,attn_mask=mask,dropout_p=0.0,is_causal=False)
                for parts in (2,4):
                    with self.subTest(mask=None if mask is None else tuple(mask.shape),parts=parts):
                        actual=reference_split_attention(q,k,v,parts=parts,dispatch=self.dispatch,
                            attn_mask=mask,dropout_p=0.0,is_causal=False)
                        torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)

    def check_processor(self, *, context=None, added=False, rope=False, fused=False):
        from diffusers.models.transformers import transformer_wan as wan
        torch.manual_seed(821)
        attention=wan.WanAttention(dim=32,heads=4,dim_head=8,
            cross_attention_dim_head=8 if context else None,
            added_kv_proj_dim=32 if added else None,processor=wan.WanAttnProcessor()).eval()
        if fused:attention.fuse_projections()
        hidden=torch.randn(2,15,32)
        encoder=torch.randn(2,context,32) if context else None
        options={}
        if rope:
            angles=torch.randn(1,15,1,8)
            options['rotary_emb']=(angles.cos(),angles.sin())
        if context:
            text=context-3 if added else context
            options['attention_mask']=torch.zeros(2,1,15,text)
        native_dispatch=wan.dispatch_attention_fn
        original=attention.processor
        with torch.inference_mode():
            expected=attention(hidden,encoder,**options)
            dispatch=partial(reference_split_attention,parts=2,dispatch=self.dispatch)
            attention.set_processor(_processor_for_dispatch(dispatch,original._attention_backend))
            actual=attention(hidden,encoder,**options)
        torch.testing.assert_close(actual,expected,rtol=3e-6,atol=3e-6)
        self.assertIs(wan.dispatch_attention_fn,native_dispatch,'Global native dispatch must stay untouched')
        attention.set_processor(original)

    def test_native_wan_rope_normalization_and_fused_projections_are_preserved(self):
        self.check_processor(rope=True)
        self.check_processor(rope=True,fused=True)

    def test_native_wan_text_and_added_image_kv_are_preserved(self):
        self.check_processor(context=17)
        self.check_processor(context=515,added=True)
        self.check_processor(context=515,added=True,fused=True)

    def test_tiny_real_vace_transformer_matches_native_with_same_weights(self):
        from diffusers import WanVACETransformer3DModel
        from diffusers.models.transformers.transformer_wan import WanAttention
        torch.manual_seed(37)
        transformer=WanVACETransformer3DModel(num_attention_heads=4,attention_head_dim=8,
            in_channels=4,out_channels=4,text_dim=16,freq_dim=4,ffn_dim=32,num_layers=2,
            vace_layers=[0],vace_in_channels=72).eval()
        args={'hidden_states':torch.randn(1,4,2,4,4),'timestep':torch.tensor([400]),
              'encoder_hidden_states':torch.randn(1,13,16),
              'control_hidden_states':torch.randn(1,72,2,4,4),'return_dict':False}
        addresses=[parameter.data_ptr() for parameter in transformer.parameters()]
        with torch.inference_mode():
            expected=transformer(**args)[0]
            count=0
            for module in transformer.modules():
                if isinstance(module,WanAttention):
                    dispatch=partial(reference_split_attention,parts=2,dispatch=self.dispatch)
                    module.set_processor(_processor_for_dispatch(dispatch,module.processor._attention_backend));count+=1
            actual=transformer(**args)[0]
        self.assertGreater(count,0)
        self.assertEqual(addresses,[parameter.data_ptr() for parameter in transformer.parameters()])
        torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-5)


@unittest.skipUnless(torch is not None and torch.cuda.device_count()>=2,
                     'Two real CUDA GPUs required; CPU references are not a GPU test')
class RealCudaPartitionTests(unittest.TestCase):
    def test_real_peer_streams_match_native_without_default_stream_assumptions(self):
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from models.vace_skyreels.parallel_attention import CudaHeadAttention
        if not (torch.cuda.can_device_access_peer(0,1) and torch.cuda.can_device_access_peer(1,0)):
            self.skipTest('These real GPU devices lack required bidirectional peer access')
        runner=CudaHeadAttention([0,1],dispatch=dispatch_attention_fn,min_tokens=1)
        primary_stream=torch.cuda.Stream(device=0);unrelated_peer_stream=torch.cuda.Stream(device=1)
        pairs=[]
        try:
            with torch.inference_mode(),torch.cuda.device(1),torch.cuda.stream(unrelated_peer_stream):
                with torch.cuda.device(0),torch.cuda.stream(primary_stream):
                    for cycle in range(8):
                        q=torch.randn(1,257,4,32,device='cuda:0',dtype=torch.float16)
                        k=torch.randn(1,269,4,32,device='cuda:0',dtype=torch.float16)
                        v=torch.randn_like(k)
                        actual=runner(q,k,v)
                        expected=dispatch_attention_fn(q,k,v,dropout_p=0.0,is_causal=False)
                        pairs.append((actual,expected))
                    runner.flush()
            primary_stream.synchronize()
            for actual,expected in pairs:torch.testing.assert_close(actual,expected,rtol=1e-2,atol=3e-3)
            self.assertEqual(runner.snapshot()['parallel_calls'],8)
            self.assertGreater(runner.snapshot()['peer_bytes'],0)
        finally:runner.close()

    def test_install_and_restore_real_tiny_wan_processors_and_config(self):
        from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
        from models.vace_skyreels.parallel_attention import install_parallel_attention
        if not (torch.cuda.can_device_access_peer(0,1) and torch.cuda.can_device_access_peer(1,0)):
            self.skipTest('These real GPU devices lack required bidirectional peer access')
        module=WanAttention(dim=32,heads=4,dim_head=8,processor=WanAttnProcessor()).eval().to('cuda:0')
        original=module.processor;hidden=torch.randn(1,97,32,device='cuda:0')
        with torch.inference_mode():
            expected=module(hidden)
            handle=install_parallel_attention(module,[0,1],min_tokens=1)
            try:
                actual=module(hidden);handle.flush()
                self.assertEqual(module._vfx_parallel_attention_config['devices'],[0,1])
                torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
            finally:handle.close()
        self.assertIs(module.processor,original)
        self.assertFalse(hasattr(module,'_vfx_parallel_attention_config'))


if __name__=='__main__':unittest.main()

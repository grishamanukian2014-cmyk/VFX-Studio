"""Run with the inference Python (Pillow); no checkpoints or CUDA needed."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.model_adapter import Control, Frame, FrameAnchor, GenerationRequest, Video
from models.vace_skyreels.conditioning import prepare_inputs


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        self.rgb=Frame(32,32,bytes([80])*32*32*3)
        self.end=Frame(16,32,bytes([240])*16*32*3)
        self.video=Video((self.rgb,)*5,16)
        self.request=GenerationRequest('test',32,32,5,16,42,source=self.video,
            references=(self.rgb,),anchors=(FrameAnchor(4,self.end),))

    def test_end_frame_black_mask_preserves_reactive_control_elsewhere(self):
        for request in (self.request,replace(self.request,source=None,controls=(Control('edges',self.video),))):
            video,mask,refs=prepare_inputs(request)
            self.assertEqual(video[0].getpixel((0,0)),(80,80,80))
            self.assertEqual([m.getpixel((16,16)) for m in mask],[255,255,255,255,0])
            self.assertEqual(video[4].getpixel((16,16)),(240,240,240))
            self.assertEqual(video[4].getpixel((0,0)),(128,128,128))
            self.assertEqual(refs[0][0].getpixel((0,0)),(80,80,80))

    def test_explicit_mask_and_prompt_only_anchors(self):
        mask=Video(tuple(Frame(32,32,bytes([v])*32*32,'L') for v in (0,255,0,255,255)),16)
        video,masks,_=prepare_inputs(replace(self.request,generation_mask=mask))
        self.assertEqual([v.getpixel((16,16))[0] for v in video],[80,128,80,128,240])
        self.assertEqual([m.getpixel((0,0)) for m in masks],[0,255,0,255,0])
        video,masks,refs=prepare_inputs(replace(self.request,source=None,references=()))
        self.assertEqual(len(video),5)
        self.assertIsNone(refs)
        self.assertEqual(video[0].getpixel((0,0)),(128,128,128))
        self.assertEqual(masks[-1].getpixel((0,0)),0)


if __name__=='__main__': unittest.main()

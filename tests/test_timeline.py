"""Timeline orchestration tests. Recording adapters here are NOT model inference."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.engine import VFXEngine
from core.media import read_video, VideoStreamWriter
from core.model_adapter import Capabilities, Frame, GenerationResult, Video, VFXModelAdapter
from core.registry import BackendRegistry
from core.resolution import normalize
from core.timeline import aligned_count, windows, window_count


class TimelineTests(unittest.TestCase):
    def test_duration_limit_keeps_masks_controls_and_boundary_frame_in_sync(self):
        from core.timeline import window_capacity
        requests = []
        class Adapter(VFXModelAdapter):
            def capabilities(self): return Capabilities('fixture', frozenset({'depth'}), 1, True, 'test')
            def validate(self, request): pass
            def load(self): pass
            def unload(self): pass
            def generate(self, request, progress=None):
                requests.append(request)
                frames = tuple(Frame(32, 32, bytes([220])*32*32*3) for _ in range(request.frame_count))
                return GenerationResult(Video(frames, request.fps), 'fixture', request.seed)
        class Plugin:
            def describe(self): return {'frame_multiple':4, 'frame_offset':1, 'frame_anchors':True,
                                       'default_chunk_frames':17, 'dimension_multiple':16}
            def validate(self, spec, config): pass
            def status(self, config): return {'available':True}
            def create(self, config, options): return Adapter()
        registry = BackendRegistry()
        registry.register('test', Plugin())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for role in ('source', 'mask', 'depth'):
                path = root/(role+'.avi')
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 24, (32,32))
                self.assertTrue(writer.isOpened())
                for index in range(30):
                    value = (255 if index%2 else 0) if role == 'mask' else index
                    writer.write(np.full((32,32,3), value, dtype='uint8'))
                writer.release()
                paths[role] = str(path)
            spec = {'prompt':'test', 'width':32, 'height':32, 'frames':30, 'fps':24,
                    'steps':1, 'guidance':1, 'seed':42, 'chunk_seconds':0.5,
                    'inputs':{'source':paths['source'], 'mask':paths['mask'], 'controls':{'depth':paths['depth']}}}
            backend = {'provider':'test', 'config':{}}
            self.assertEqual(window_capacity(spec, backend, Plugin().describe()), 9)
            VFXEngine(registry).generate(spec, backend, root/'result.mp4')
            self.assertEqual(len(requests),4)
            for ordinal, request in enumerate(requests):
                self.assertLessEqual(request.frame_count/24,0.5)
                start = ordinal*8
                for index, frame in enumerate(request.source.frames):
                    expected = min(29, start+index)
                    self.assertEqual(frame.pixels[0],expected)
                    self.assertEqual(request.controls[0].video.frames[index].pixels[0],expected)
                    self.assertEqual(request.generation_mask.frames[index].pixels[0],255 if expected%2 else 0)
                if ordinal:
                    self.assertEqual(request.anchors[0].index,0)
                    self.assertEqual(request.anchors[0].image.pixels[0],220)

    def test_encoder_preserves_fractional_fps(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fractional.mp4'
            with VideoStreamWriter(path,64,48,30000/1001) as writer:
                for _ in range(6): writer.append(Frame(64,48,bytes([120])*64*48*3))
            cap=cv2.VideoCapture(str(path))
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),30000/1001,places=6)
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),6)
            finally: cap.release()

    def test_windows_cover_every_frame_exactly_once_after_overlap_removal(self):
        for capacity in (5,17,81):
            for total in range(1,1001):
                plan = list(windows(total,capacity))
                self.assertEqual(len(plan),window_count(total,capacity))
                indices = []
                for ordinal,part in enumerate(plan):
                    self.assertLessEqual(part.padded,capacity)
                    self.assertEqual((part.padded-1)%4,0)
                    self.assertGreaterEqual(part.padded,part.count)
                    indices.extend(range(part.start+bool(ordinal),part.start+part.count))
                self.assertEqual(indices,list(range(total)))
                self.assertTrue(plan[-1].final)
        for capacity in (1,2,16,17.0,None):
            with self.assertRaises(ValueError): list(windows(18,capacity))

    def test_source_timeline_overrides_manual_fields_only_when_enabled(self):
        for inputs in ({'source':'asset'},{'controls':{'edges':'asset'}}):
            spec = {'width':32,'height':32,'frames':81,'fps':16,'inputs':inputs}
            metadata = {'asset':{'width':64,'height':48,'frames':302,'fps':29.97}}
            manual = normalize(spec,{'dimension_multiple':16},metadata=metadata)
            self.assertEqual((manual['frames'],manual['fps']),(81,16))
            auto = normalize(dict(spec,match_source=True),{'dimension_multiple':16},metadata=metadata)
            self.assertEqual((auto['frames'],auto['fps']),(302,29.97))

    def test_streaming_engine_exact_export_anchors_and_cleanup(self):
        requests,events = [],[]
        state = {'loads':0,'unloads':0,'fail':False}
        class RecordingAdapter(VFXModelAdapter):
            def capabilities(self): return Capabilities('unit-test-only',frozenset(),0,False,'NOT inference')
            def load(self): state['loads']+=1
            def unload(self): state['unloads']+=1
            def validate(self,r):
                assert r.frame_count==aligned_count(r.frame_count) and r.frame_count<=17
            def generate(self,r,progress=None):
                requests.append(r)
                if state['fail'] and len(requests)==2: raise RuntimeError('Deliberate test failure')
                if progress: progress(1,1)
                self._event_callback({'type':'stage','stage':'test decode'})
                # Distinguishable output tests that the NEXT window receives generated RGB.
                frames = tuple(Frame(r.width,r.height,bytes([220])*r.width*r.height*3) for _ in range(r.frame_count))
                return GenerationResult(Video(frames,r.fps),'unit-test-only',r.seed)
        class Plugin:
            def describe(self): return {'dimension_multiple':16,'frame_multiple':4,'frame_offset':1,
                'frame_anchors':True,'default_chunk_frames':17}
            def validate(self,spec,config): pass
            def status(self,config): return {'available':True}
            def create(self,config,options): return RecordingAdapter()
        registry=BackendRegistry(); registry.register('test',Plugin())
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'source.avi'; end=root/'end.png'; ref=root/'ref.png'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'FFV1'),29.97,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(242): writer.write(np.full((48,64,3),i%200,dtype='uint8'))
            writer.release()
            cv2.imwrite(str(end),np.full((48,64,3),250,dtype='uint8'))
            cv2.imwrite(str(ref),np.full((48,64,3),80,dtype='uint8'))
            decoded=read_video(source,64,48,3,29.97,start_frame=17)
            self.assertEqual([f.pixels[0] for f in decoded.frames],[17,18,19])
            spec={'prompt':'test','width':270,'height':270,'frames':81,'fps':16,'match_source':True,
                'steps':1,'guidance':1,'seed':42,'inputs':{'source':str(source),'end_frame':str(end),'references':[str(ref)]}}
            output=root/'result.mp4'; backend={'provider':'test','config':{}}
            result=VFXEngine(registry).generate(spec,backend,output,events.append)
            self.assertEqual((result.frame_count,result.fps),(242,29.97))
            self.assertEqual(state,{'loads':1,'unloads':1,'fail':False})
            self.assertEqual(len(requests),16)
            self.assertEqual(requests[0].anchors,())
            for r in requests[1:-1]:
                self.assertEqual([(a.index,a.image.pixels[0]) for a in r.anchors],[(0,220)])
            self.assertEqual([(a.index,a.image.pixels[0]) for a in requests[-1].anchors],[(0,220),(1,250),(2,250),(3,250),(4,250)])
            self.assertEqual([f.pixels[0] for f in requests[-1].source.frames],[40,41,41,41,41])
            self.assertTrue(all(r.references[0].pixels[0]==80 for r in requests))
            self.assertEqual([r.seed for r in requests],list(range(42,58)))
            cap=cv2.VideoCapture(str(output)); count=0
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),29.97,places=2)
            while cap.read()[0]: count+=1
            cap.release(); self.assertEqual(count,242)
            progress=[e['overall'] for e in events if e['type']=='progress']
            self.assertEqual(progress,sorted(progress))
            state['fail']=True; requests.clear()
            with self.assertRaisesRegex(RuntimeError,'Deliberate test failure'):
                VFXEngine(registry).generate(spec,backend,root/'failure.mp4')
            self.assertFalse((root/'failure.mp4').exists())
            self.assertFalse((root/'failure.partial.mp4').exists())
            self.assertEqual(state['unloads'],2)


if __name__=='__main__': unittest.main()

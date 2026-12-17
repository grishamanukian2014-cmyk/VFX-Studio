import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from core.resolution import align, normalize
from core.engine import VFXEngine
from core.registry import BackendRegistry
from core.model_adapter import VFXModelAdapter


class ResolutionTests(unittest.TestCase):
    def test_source_metadata_overrides_stale_manual_dimensions(self):
        spec = {'width':270, 'height':270, 'inputs':{'source':'asset'}}
        result = normalize(spec, {'dimension_multiple':16}, metadata={'asset':{'width':270,'height':480}})
        self.assertEqual((result['width'],result['height']),(272,480))
        self.assertEqual(spec['height'],270)

    def test_control_video_and_4k(self):
        result = normalize({'inputs':{'controls':{'depth':'asset'}}}, {'dimension_multiple':16},
            metadata={'asset':{'width':3840,'height':2160}})
        self.assertEqual((result['width'],result['height']),(1920,1088))
        self.assertEqual(align(270,480,32),(256,480))

    def test_real_file_reaches_adapter_load_without_resolution_error(self):
        import cv2
        import numpy as np
        seen = []
        class Adapter(VFXModelAdapter):
            def capabilities(self): return None
            def validate(self, request):
                seen.append((request.width,request.height))
                if request.source:
                    assert request.source.frames[0].width == 272
            def load(self): raise RuntimeError('Reached real load boundary; no inference simulated')
            def unload(self): pass
            def generate(self, request, progress=None): raise AssertionError('Must not run')
        class Plugin:
            def describe(self): return {'dimension_multiple':16}
            def validate(self, spec, config): assert spec['width'] == 272 and spec['height'] == 480
            def status(self, config): return {'available':True}
            def create(self, config, options): return Adapter()
        registry = BackendRegistry(); registry.register('test', Plugin())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'source.avi'
            writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'FFV1'),16,(270,480))
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((480,270,3),dtype='uint8')); writer.release()
            spec = {'prompt':'test','width':270,'height':270,'frames':1,'fps':16,'steps':1,'guidance':1,'seed':42,
                'inputs':{'source':str(path)}}
            with self.assertRaisesRegex(RuntimeError,'Reached real load boundary'):
                VFXEngine(registry).generate(spec,{'provider':'test','config':{}},Path(temp)/'out.mp4')
            self.assertFalse((Path(temp)/'out.mp4').exists())
            self.assertEqual(seen,[(272,480),(272,480)])

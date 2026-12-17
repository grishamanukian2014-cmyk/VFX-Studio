"""Native H3 admission and metadata contracts, without importing ML packages."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from models.minimax_h3.plugin import MiniMaxH3Plugin
from core.resolution import normalize
from core.timeline import windows,window_capacity
from core.model_adapter import GenerationRequest


class H3ContractTests(unittest.TestCase):
    def test_geometry_duration_and_defaults_follow_backend(self):
        caps=MiniMaxH3Plugin().describe()
        spec=normalize({'prompt':'test','inputs':{'source':'video'},'match_source':True,
            'seed':42,'chunk_seconds':10},caps,metadata={'video':{
                'width':1920,'height':1080,'frames':601,'fps':30}})
        self.assertEqual((spec['width'],spec['height']),(1344,768))
        self.assertEqual((spec['frames'],spec['fps']),(481,24))
        self.assertEqual((spec['steps'],spec['guidance']),(50,1))
        capacity=window_capacity(spec,{'config':{}},caps)
        plan=list(windows(spec['frames'],capacity,17,5))
        self.assertEqual(capacity,226)
        self.assertEqual(len(plan),3)
        self.assertEqual(sum(part.count-(index>0) for index,part in enumerate(plan)),481)
        legacy=normalize({}, {})
        self.assertEqual((legacy['steps'],legacy['guidance']),(30,5))

    def test_no_fake_inference_or_download(self):
        plugin=MiniMaxH3Plugin()
        with tempfile.TemporaryDirectory() as directory:
            config={'model_dir':directory,'control_checkpoint':str(Path(directory)/'missing.safetensors')}
            self.assertFalse(plugin.status(config)['available'])
            adapter=plugin.create(config,{})
            request=GenerationRequest('test',32,32,22,24,42,50,1)
            with self.assertRaisesRegex(RuntimeError,'не загружена'):
                adapter.generate(request)
        with self.assertRaises(ValueError): plugin.create({}, {'invented_quant':True})


if __name__=='__main__': unittest.main()

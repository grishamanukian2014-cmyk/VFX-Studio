"""Warm-worker orchestration contracts with an explicitly non-inference adapter."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from core.adapter_session import AdapterSession
from core.engine import VFXEngine
from core.model_adapter import Frame, GenerationResult, Video, VFXModelAdapter
from core.registry import BackendRegistry


class WarmAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.spec = {'prompt':'first-user-scene', 'negative_prompt':'first-negative',
                     'width':16, 'height':16, 'frames':1, 'fps':16, 'steps':1,
                     'guidance':1, 'seed':42, 'inputs':{}}
        self.backend = {'provider':'test', 'config':{}}
        self.state = {'loads':0, 'unloads':0, 'resets':0, 'fail':None,
                      'configured':0, 'fingerprint':'immutable-test-model', 'instances':[]}
        state = self.state
        class RecordingAdapter(VFXModelAdapter):
            def capabilities(self):
                raise AssertionError('This adapter is only an orchestration fixture')
            def configure_workload(self, request):
                state['configured'] += 1
                self.request = request
            def set_checkpoint_context(self, context):
                self.checkpoint = context
            def load(self):
                state['loads'] += 1
                if state['fail'] == 'load':
                    raise RuntimeError('Deliberate load failure')
            def unload(self):
                state['unloads'] += 1
            def validate(self, request):
                pass
            def reset_request_state(self):
                state['resets'] += 1
                self.request = self.conditioning = self.checkpoint = None
                if state['fail'] == 'reset':
                    raise RuntimeError('Deliberate reset failure')
            def generate(self, request, progress=None):
                self.request = request
                self.conditioning = (request.prompt, request.references, request.source)
                self._event_callback({'type':'stage','stage':'TEST-only adapter operation'})
                if state['fail'] == 'generate':
                    raise RuntimeError('Deliberate generate failure')
                frame = Frame(request.width,request.height,bytes([request.seed%256])*request.width*request.height*3)
                return GenerationResult(Video((frame,)*request.frame_count,request.fps),'TEST-only-no-inference',request.seed)
        class Plugin:
            def describe(self):
                return {'dimension_multiple':16,'frame_multiple':4,'frame_offset':1,
                        'frame_anchors':True,'default_chunk_frames':5}
            def validate(self, spec, config):
                pass
            def status(self, config):
                result = {'available':True,'fingerprint':state['fingerprint']}
                if 'residency_fingerprint' in state:
                    result['residency_fingerprint'] = state['residency_fingerprint']
                return result
            def create(self, config, options):
                adapter = RecordingAdapter()
                state['instances'].append(adapter)
                return adapter
        self.plugin = Plugin()
        self.registry = BackendRegistry()
        self.registry.register('test',self.plugin)
        self.session = AdapterSession()
        self.addCleanup(self.session.close)
        self.engine = VFXEngine(self.registry,adapter_session=self.session)
        class Writer:
            def __init__(self, path, *args):
                self.path,self.count = path,0
            def __enter__(self):
                return self
            def append(self, frame):
                self.count += 1
            def __exit__(self, kind, error, traceback):
                if kind is None:
                    self.path.write_bytes(b'TEST-only export fixture; no AI video')
        self.patch = patch('core.media.VideoStreamWriter',Writer)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def generate(self, index, *, changes=None, backend=None, events=None, engine=None):
        spec = deepcopy(self.spec)
        spec.update(changes or {})
        return (engine or self.engine).generate(spec,backend or self.backend,
            self.folder/f'job-{index}.mp4',events.append if events is not None else lambda _:None)

    def test_two_users_reuse_weights_without_request_or_callback_retention(self):
        first,second = [],[]
        self.generate(1,events=first)
        adapter = self.state['instances'][0]
        self.assertIsNone(adapter._event_callback)
        self.assertIsNone(adapter.request)
        self.assertIsNone(adapter.checkpoint)
        first_count = len(first)
        self.generate(2,changes={'prompt':'second-user-scene','negative_prompt':'other-negative',
                                'seed':99,'steps':2},events=second)
        self.assertEqual(self.state['loads'],1)
        self.assertEqual(self.state['configured'],1)
        self.assertEqual(self.state['unloads'],0)
        self.assertEqual(self.state['resets'],2)
        self.assertEqual(len(first),first_count)
        self.assertTrue(any(event.get('model_reused') for event in second))
        self.assertIsNone(adapter.request)
        self.assertIsNone(adapter.conditioning)
        self.assertIsNone(adapter.checkpoint)
        self.assertIsNone(adapter._event_callback)
        self.session.close()
        self.assertEqual(self.state['unloads'],1)
        self.session.close()
        self.assertEqual(self.state['unloads'],1)

    def test_legacy_engine_still_loads_and_unloads_each_job(self):
        engine = VFXEngine(self.registry)
        self.generate(1,engine=engine)
        self.generate(2,engine=engine)
        self.assertEqual((self.state['loads'],self.state['unloads']),(2,2))

    def test_backend_options_and_fingerprint_changes_evict_before_loading(self):
        self.generate(1)
        backend = {'provider':'test','config':{'dtype':'float16'}}
        self.generate(2,backend=backend)
        self.generate(3,backend=backend,changes={'options':{'dtype':'bfloat16'}})
        self.state['fingerprint'] = 'changed-immutable-model'
        self.generate(4,backend=backend,changes={'options':{'dtype':'bfloat16'}})
        self.assertEqual((self.state['loads'],self.state['unloads']),(4,3))

    def test_larger_geometry_or_reference_count_reloads_admission_plan(self):
        self.generate(1)
        self.generate(2,changes={'width':32})
        reference = self.folder/'reference.test'
        reference.write_bytes(b'TEST-only reference identity')
        frame = Frame(16,16,bytes(16*16*3))
        with patch('core.media.read_reference',return_value=frame):
            self.generate(3,changes={'width':32,'inputs':{'references':[str(reference)]}})
        self.assertEqual((self.state['loads'],self.state['unloads']),(3,2))

    def test_residency_identity_invalidates_components_without_changing_legacy_identity(self):
        self.state['residency_fingerprint'] = 'components-A'
        self.generate(1)
        self.state['residency_fingerprint'] = 'components-B'
        self.generate(2)
        self.assertEqual(self.state['fingerprint'],'immutable-test-model')
        self.assertEqual((self.state['loads'],self.state['unloads']),(2,1))

    def test_missing_fingerprint_or_reset_hook_disables_warm_retention(self):
        self.state['fingerprint'] = None
        self.generate(1)
        self.generate(2)
        self.assertEqual((self.state['loads'],self.state['unloads']),(2,2))
        self.state['fingerprint'] = 'known-model'
        create = self.plugin.create
        def without_reset(*args):
            adapter = create(*args)
            adapter.reset_request_state = None
            return adapter
        with patch.object(self.plugin,'create',side_effect=without_reset):
            self.generate(3)
            self.generate(4)
        self.assertEqual((self.state['loads'],self.state['unloads']),(4,4))

    def test_load_inference_and_reset_failures_evict_owned_adapter(self):
        for index,operation in enumerate(('load','generate','reset')):
            with self.subTest(operation=operation):
                self.state['fail'] = operation
                with self.assertRaisesRegex(RuntimeError,'Deliberate '+operation+' failure'):
                    self.generate(index)
                self.assertFalse(self.session.loaded)
                self.assertEqual(self.state['unloads'],index+1)
        self.state['fail'] = None
        self.generate(4)
        self.assertEqual(self.state['loads'],4)

    def test_export_failure_evicts_a_previously_loaded_model(self):
        self.generate(1)
        with patch('core.media.VideoStreamWriter',side_effect=OSError('Deliberate export failure')):
            with self.assertRaisesRegex(OSError,'Deliberate export failure'):
                self.generate(2)
        self.assertFalse(self.session.loaded)
        self.assertEqual((self.state['loads'],self.state['unloads']),(1,1))

    def test_concurrent_use_and_closed_session_are_rejected(self):
        adapter,_ = self.session.acquire(self.plugin,self.backend,{},'test','shape')
        with self.assertRaisesRegex(RuntimeError,'one job at a time'):
            self.session.acquire(self.plugin,self.backend,{},'test','shape')
        with self.assertRaisesRegex(RuntimeError,'during a job'):
            self.session.close()
        self.session.release(adapter,success=False)
        self.session.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):
            self.generate(1)


class NativeAdapterResetTests(unittest.TestCase):
    def test_vace_reset_removes_request_buffers_but_retains_model_and_wrappers(self):
        from models.vace_skyreels.adapter import LocalModelFiles, VaceSkyreelsAdapter
        from models.vace_skyreels.conditioning_cache import ConditioningCache
        class Scheduler:
            config = {'solver_order':2}
            def __init__(self):
                self.last_sample = self.model_outputs = object()
            @classmethod
            def from_config(cls, config):
                result = cls()
                result.last_sample = None
                result.model_outputs = [None,None]
                return result
        class VAE:
            def __init__(self):
                self.cache = object()
            def clear_cache(self):
                self.cache = None
        pipeline = SimpleNamespace(vae=VAE(),scheduler=Scheduler())
        cache = ConditioningCache(pipeline,'TEST-only-model')
        installed = object()
        cache._restores.append(installed)
        cache.store.entries['TEST-user-tensor'] = object()
        cache.store.cpu_size = 50
        cache.store.hits = 10
        cache._prepared = cache._prepared_keys = cache._last_inputs = object()
        cache._encode_keys = cache._current_keys = object()
        adapter = VaceSkyreelsAdapter(LocalModelFiles(Path('not-weights'),Path('not-components')))
        adapter._pipeline,adapter._conditioning_cache = pipeline,cache
        adapter._workload = adapter._checkpoint_context = object()
        adapter.reset_request_state()
        self.assertIs(adapter._pipeline,pipeline)
        self.assertIs(adapter._conditioning_cache,cache)
        self.assertEqual(cache._restores,[installed])
        self.assertFalse(cache.store.entries)
        self.assertEqual(cache.store.cpu_size,0)
        self.assertEqual(cache.store.hits,0)
        for name in ('_prepared','_prepared_keys','_last_inputs','_encode_keys','_current_keys'):
            self.assertIsNone(getattr(cache,name))
        self.assertIsNone(adapter._workload)
        self.assertIsNone(adapter._checkpoint_context)
        self.assertIsNone(pipeline.vae.cache)
        self.assertIsNone(pipeline.scheduler.last_sample)
        self.assertEqual(pipeline.scheduler.model_outputs,[None,None])


if __name__ == '__main__':
    unittest.main()

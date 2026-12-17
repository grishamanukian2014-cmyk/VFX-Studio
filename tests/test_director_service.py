"""Real world/job coordination boundaries. Fixtures never perform inference."""
import asyncio
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from api import JobRequest
from core.assets import AssetStore
from core.configuration import EngineConfig, read_json
from core.jobs import JobService
from core.registry import BackendRegistry
from models.vace_skyreels.plugin import VaceSkyreelsPlugin
from orchestration import PlanValidationError, PlannerUnavailable
from orchestration.service import CoordinatorBusy, DirectorService
from world import WorldStore


HERO, SHOT, FACT = ('1'*32, '2'*32, '3'*32)


def author_document():
    return {'title':'Сцена режиссёра', 'script':'  Сцена 3.\nГерой теряет меч.\n\n',
        'world_description':'Две луны.', 'style':'Мягкий дневной свет',
        'entities':[{'id':HERO,'name':'Герой','kind':'character',
                     'properties':{'cloak':'blue','sword':True}}],
        'facts':[{'id':FACT,'entity_id':HERO,'property':'sword','value':False,
                  'story_from':3,'source':'director','citation':'Сцена 3'}],
        'shots':[{'id':SHOT,'title':'После потери','story_time':4,
                  'brief':'Герой осматривает пустую руку','entity_ids':[HERO],
                  'conditioning':'none'}]}


class MetadataOnlyPlugin:
    """Use actual VACE capabilities, but deliberately prohibit adapter creation."""
    def __init__(self):
        self.capabilities = VaceSkyreelsPlugin().describe()
        self.fingerprint = 'test-only-no-model'

    def describe(self): return deepcopy(self.capabilities)
    def validate(self, spec, config):
        if spec['width'] % 16 or spec['height'] % 16: raise ValueError('Unaligned test request')
    def status(self, config): return {'available':True,'fingerprint':self.fingerprint}
    def create(self, config, options): raise AssertionError('No inference adapter in coordination tests')


class NoInferenceExecutor:
    """A cancellable queue fixture. It produces no image or video."""
    def __init__(self): self.calls = []
    async def run(self, payload, folder, on_event):
        self.calls.append(deepcopy(payload))
        await asyncio.Event().wait()


class DirectorServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.config = EngineConfig(self.folder,Path(sys.executable),'fixture',
            {'fixture':{'provider':'test-only','config':{}}},{})
        self.registry = BackendRegistry()
        self.plugin = MetadataOnlyPlugin()
        self.registry.register('test-only',self.plugin)
        self.assets = AssetStore(self.folder)
        self.store = WorldStore(self.folder)
        self.executor = NoInferenceExecutor()
        self.jobs = JobService(self.config,self.registry,self.executor)
        self.service = DirectorService(self.store,self.config,self.registry,self.assets,self.jobs,
            validate_spec=lambda spec:JobRequest.model_validate(spec).model_dump())
        self.revision = self.store.create_project(author_document())
        self.project = self.revision['project_id']

    async def asyncTearDown(self):
        await self.service.close()
        await self.jobs.close()
        for attempt in range(20):
            try:
                self.temp.cleanup(); break
            except OSError as exc:
                if getattr(exc,'winerror',None) != 145 or attempt == 19: raise
                await asyncio.sleep(.05)

    async def prepare(self, **kwargs):
        return await self.service.prepare(self.project,self.revision['id'],SHOT,
            settings={'width':32,'height':32,'frames':1,'steps':1,'match_source':False},**kwargs)

    def add_short_video(self, role='source'):
        # Real FFmpeg output/decoder metadata; no learned model is invoked.
        from core.media import VideoStreamWriter
        from core.model_adapter import Frame
        ident = ('5' if role=='source' else '6')*32
        path = self.assets.folder/(ident+'.mp4')
        with VideoStreamWriter(path,32,48,24) as writer:
            for level in (0,50,100): writer.append(Frame(32,48,bytes([level])*(32*48*3)))
        self.assets.add(self.assets.inspect(ident,path,'short.mp4',role))
        document = deepcopy(self.revision['document'])
        document['shots'][0]['conditioning'] = role
        document['shots'][0]['inputs'] = ({'source':ident} if role=='source' else {'controls':{role:ident}})
        self.revision = self.store.revise(self.project,self.revision['id'],document)
        return ident,path

    def native_validate(self, spec, config):
        # Exercise actual adapter argument checks, including its concrete-seed
        # requirement. These checks do not open checkpoints or load a model.
        VaceSkyreelsPlugin().validate(spec,{'checkpoint':str(self.folder/'not-loaded.safetensors'),
                                         'components':str(self.folder/'not-loaded-components')})

    async def test_actual_manual_plan_keeps_world_and_run_provenance(self):
        record = await self.prepare()
        self.assertEqual(record['plan']['planner'],'manual')
        self.assertFalse(record['plan']['ai'])
        self.assertIn('sword: false',record['plan']['spec']['prompt'])
        self.assertEqual(self.store.get_revision(self.project)['document']['script'],author_document()['script'])
        changed = deepcopy(self.revision['document']); changed['script'] += 'Правка позднее'
        newest = self.store.revise(self.project,self.revision['id'],changed)
        result = await self.service.execute(self.project,record['id'])
        self.assertNotEqual(newest['id'],result['run']['revision_id'])
        self.assertEqual(result['run']['revision_id'],self.revision['id'])
        job = result['job']
        self.assertEqual(job['status'],'queued')
        self.assertEqual(job['provenance']['plan_id'],record['id'])
        self.assertEqual(job['provenance']['scene_revision'],self.revision['id'])
        payload = read_json(self.folder/'jobs'/job['id']/'request.json')
        self.assertEqual(payload['provenance'],job['provenance'])
        self.assertEqual(self.service.runs(self.project)[0]['job']['id'],job['id'])
        self.assertEqual(self.service.runs(self.project)[0]['quality']['semantic'],'not_evaluated')
        self.assertEqual(self.executor.calls,[])

    async def test_backend_selection_is_not_forwarded_as_an_unknown_generation_setting(self):
        record = await self.service.prepare(self.project,self.revision['id'],SHOT,
            settings={'backend':'fixture','width':32,'height':32,'frames':1,'steps':1,'match_source':False})
        self.assertEqual(record['plan']['spec']['backend'],'fixture')

    async def test_short_source_and_control_keep_actual_geometry_through_enqueue(self):
        for role in ('source','edges'):
            with self.subTest(role=role):
                self.add_short_video(role)
                with patch.object(self.plugin,'validate',side_effect=self.native_validate):
                    record = await self.service.prepare(self.project,self.revision['id'],SHOT,
                        settings={'steps':1,'match_source':True})
                    expected = {'width':32,'height':48,'frames':3,'fps':24}
                    self.assertEqual({key:record['plan']['spec'][key] for key in expected},expected)
                    result = await self.service.execute(self.project,record['id'])
                self.assertEqual({key:result['job']['settings'][key] for key in expected},expected)
                self.assertEqual(result['run']['revision_id'],self.revision['id'])
        self.assertEqual(self.executor.calls,[])

    async def test_prepare_uses_decoded_geometry_when_cached_asset_dimensions_are_stale(self):
        ident,_ = self.add_short_video()
        self.assets.items[ident].update(width=64,height=64)
        record = await self.service.prepare(self.project,self.revision['id'],SHOT,settings={'steps':1})
        self.assertEqual((record['plan']['spec']['width'],record['plan']['spec']['height']),(32,48))
        result = await self.service.execute(self.project,record['id'])
        self.assertEqual((result['job']['settings']['width'],result['job']['settings']['height']),(32,48))

    async def test_changed_decoded_geometry_requires_a_new_plan_before_enqueue(self):
        from core.media import VideoStreamWriter
        from core.model_adapter import Frame
        _,path = self.add_short_video()
        record = await self.service.prepare(self.project,self.revision['id'],SHOT,settings={'steps':1})
        with VideoStreamWriter(path,48,64,24) as writer:
            for level in (0,50,100): writer.append(Frame(48,64,bytes([level])*(48*64*3)))
        with self.assertRaisesRegex(ValueError,'Параметры видео изменились'):
            await self.service.execute(self.project,record['id'])
        self.assertEqual(self.jobs.list(),[])
        self.assertEqual(self.store.runs(self.project),[])

    async def test_random_seed_is_fixed_before_real_vace_validation_and_reused_by_job(self):
        # Actual native request validation; no weights, Torch or inference.
        native = VaceSkyreelsPlugin()
        files = {'checkpoint':str(self.folder/'absent.safetensors'),
                 'components':str(self.folder/'absent-components')}
        self.plugin.validate = lambda spec,config:native.validate(spec,files)
        with patch('orchestration.service.secrets.randbelow',return_value=123456):
            record = await self.prepare()
        self.assertEqual(record['plan']['spec']['seed'],123456)
        result = await self.service.execute(self.project,record['id'])
        self.assertEqual(result['job']['seed'],123456)
        self.assertEqual(self.executor.calls,[])

    async def test_backend_configuration_change_invalidates_plan_without_provider_fingerprint(self):
        self.plugin.fingerprint = None
        record = await self.prepare()
        self.config.backends['fixture']['config']['endpoint'] = 'different-endpoint'
        with self.assertRaisesRegex(ValueError,'Конфигурация'):
            await self.service.execute(self.project,record['id'])
        self.assertEqual(self.jobs.list(),[])

    async def test_lineage_failure_cancels_queued_job_before_it_can_execute(self):
        record = await self.prepare()
        with patch.object(self.store,'link_run',side_effect=RuntimeError('SQLite fixture failure')):
            with self.assertRaisesRegex(RuntimeError,'SQLite fixture failure'):
                await self.service.execute(self.project,record['id'])
        job = self.jobs.list()[0]
        self.assertEqual(job['status'],'cancelled')
        self.assertNotIn(job['id'],self.jobs._payloads)
        self.assertEqual(self.store.runs(self.project),[])
        self.assertEqual(self.executor.calls,[])

    async def test_changed_material_content_invalidates_a_saved_plan_before_enqueue(self):
        import cv2
        import numpy as np
        ident = '4'*32
        path = self.assets.folder/(ident+'.png')
        ok, encoded = cv2.imencode('.png',np.full((32,32,3),30,dtype='uint8'))
        self.assertTrue(ok); path.write_bytes(encoded.tobytes())
        self.assets.add(self.assets.inspect(ident,path,'reference.png','reference'))
        document = deepcopy(self.revision['document'])
        document['shots'][0]['inputs']['references'] = [ident]
        self.revision = self.store.revise(self.project,self.revision['id'],document)
        record = await self.prepare()
        before = path.stat()
        ok, encoded = cv2.imencode('.png',np.full((32,32,3),60,dtype='uint8'))
        self.assertTrue(ok); path.write_bytes(encoded.tobytes())
        os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'изменились'):
            await self.service.execute(self.project,record['id'])
        self.assertEqual(self.jobs.list(),[])
        self.assertEqual(self.store.runs(self.project),[])

    async def test_changed_model_or_capabilities_requires_new_plan(self):
        record = await self.prepare()
        self.plugin.fingerprint = 'different-test-model'
        with self.assertRaisesRegex(ValueError,'Модель'):
            await self.service.execute(self.project,record['id'])
        self.plugin.fingerprint = 'test-only-no-model'
        self.plugin.capabilities['default_chunk_frames'] = 13
        with self.assertRaisesRegex(ValueError,'Возможности'):
            await self.service.execute(self.project,record['id'])
        self.assertEqual(self.jobs.list(),[])

    async def test_required_unsupported_constraint_never_persists_or_enqueues(self):
        document = deepcopy(self.revision['document'])
        document['shots'][0]['constraints'] = [{'kind':'shape','mode':'required','target_id':HERO}]
        self.revision = self.store.revise(self.project,self.revision['id'],document)
        with self.assertRaises(PlanValidationError): await self.prepare()
        self.assertEqual(self.store.plans(self.project),[])
        self.assertEqual(self.jobs.list(),[])

    async def test_manual_prepare_allowed_while_generation_is_queued_but_ollama_is_not(self):
        record = await self.prepare()
        await self.service.execute(self.project,record['id'])
        self.assertTrue(self.jobs.has_pending)
        manual = await self.prepare()
        self.assertFalse(manual['plan']['ai'])
        with self.assertRaises(CoordinatorBusy): await self.prepare(planner='ollama',model='no-model')
        self.assertEqual(len(self.store.plans(self.project)),2)

    async def test_planner_failure_has_no_automatic_manual_fallback(self):
        class UnavailableFixture:
            def build(self,*args,**kwargs): raise PlannerUnavailable('TEST unavailable local AI')
        with patch.object(self.service,'_ollama',return_value=UnavailableFixture()):
            with self.assertRaisesRegex(PlannerUnavailable,'TEST unavailable'):
                await self.prepare(planner='ollama',model='test-only')
        self.assertEqual(self.store.plans(self.project),[])
        self.assertFalse(self.service.ai_busy)
        self.assertEqual(self.jobs.list(),[])

    async def test_malformed_provider_output_does_not_persist_plan(self):
        class InvalidFixture:
            def build(self,*args,**kwargs): return {'spec':{'prompt':'bad','width':'not-a-number'}}
        with patch.object(self.service,'_ollama',return_value=InvalidFixture()):
            with self.assertRaises(ValueError): await self.prepare(planner='ollama',model='test-only')
        self.assertEqual(self.store.plans(self.project),[])
        self.assertEqual(self.jobs.list(),[])


if __name__ == '__main__': unittest.main()

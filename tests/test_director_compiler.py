"""Director semantics and real HTTP protocol, never synthetic AI/model inference."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from orchestration import (ManualPlanner,OllamaPlanner,UnconfiguredAIPlanner,
                           PlanValidationError,PlannerUnavailable,ToolRegistry,resolve_shot)
from models.vace_skyreels.plugin import VaceSkyreelsPlugin

HERO,OTHER,SHOT = 'a'*32,'b'*32,'c'*32
DEPTH,EDGES,SOURCE,MASK,REF = [value*32 for value in 'defgh']


def document():
    return {'version':1,'title':'A screenplay','script':'Full screenplay retained for the actual AI planner.',
        'world_description':'Night in a quiet city.','style':'Natural film lighting.',
        'entities':[{'id':HERO,'name':'Hero','kind':'character','description':'A traveler.',
                     'properties':{'cloak':'blue','sword':True},'reference_ids':[]},
                    {'id':OTHER,'name':'Unrelated','kind':'object','description':'Not in this shot.',
                     'properties':{},'reference_ids':[]}],
        'facts':[{'id':'1'*32,'entity_id':HERO,'property':'sword','value':True,'story_to':2,'source':'director'},
                 {'id':'2'*32,'entity_id':HERO,'property':'sword','value':False,'story_from':3,'source':'director'},
                 {'id':'3'*32,'entity_id':HERO,'property':'cloak','value':'red','source':'assumption'}],
        'shots':[{'id':SHOT,'title':'After the loss','story_time':4,'brief':'The hero walks past the camera.',
                  'entity_ids':[HERO],'conditioning':'none','inputs':{},'constraints':[]}]}


def assets():
    return {value:{'id':value,'role':role,'width':32,'height':32,'frames':1,'fps':16}
            for value,role in ((DEPTH,'depth'),(EDGES,'edges'),(SOURCE,'source'),(MASK,'mask'),(REF,'reference'))}


class CompilerTests(unittest.TestCase):
    def setUp(self): self.capabilities = VaceSkyreelsPlugin().describe()

    def build(self, value=None, **kwargs):
        return ManualPlanner().build(value or document(),SHOT,scene_revision='r1',backend='vace',
                                     capabilities=self.capabilities,assets=assets(),**kwargs)

    def test_story_time_is_not_generation_order_and_assumptions_are_not_canon(self):
        value = document()
        present = self.build(value)
        self.assertIn('sword: false',present['spec']['prompt'])
        self.assertIn('cloak: "blue"',present['spec']['prompt'])
        self.assertNotIn('red',present['spec']['prompt'])
        self.assertEqual(present['provenance']['unconfirmed_fact_ids'],['3'*32])
        value['shots'][0]['story_time'] = 1
        flashback = self.build(value)
        self.assertIn('sword: true',flashback['spec']['prompt'])
        self.assertEqual(value['entities'][0]['properties']['sword'],True)
        self.assertFalse(present['ai'])
        self.assertEqual(present['planner'],'manual')
        self.assertNotIn(value['script'],present['spec']['prompt'])

    def test_unrelated_entity_edits_and_global_revision_do_not_reset_prompt_context(self):
        value = document()
        first = self.build(value)
        value['entities'][1]['description'] = 'A different unseen object.'
        value['script'] += ' A new unrelated later scene.'
        second = ManualPlanner().build(value,SHOT,scene_revision='r2',backend='vace',
            capabilities=self.capabilities,assets=assets())
        self.assertEqual(first['context_key'],second['context_key'])
        self.assertNotEqual(first['scene_revision'],second['scene_revision'])
        self.assertNotEqual(first['provenance']['script_sha256'],second['provenance']['script_sha256'])

    def test_conflicting_active_director_facts_require_resolution(self):
        value = document()
        value['facts'].append({'id':'4'*32,'entity_id':HERO,'property':'sword','value':True,
                               'story_from':4,'source':'director'})
        with self.assertRaises(PlanValidationError) as error: self.build(value)
        self.assertEqual(error.exception.code,'conflicting_canon')
        self.assertEqual(error.exception.issues[0]['property'],'sword')

    def test_only_selected_depth_reaches_native_spec(self):
        value = document()
        value['shots'][0].update(conditioning='depth',inputs={'source':SOURCE,'mask':MASK,
                                                           'controls':{'depth':DEPTH,'edges':EDGES}})
        plan = self.build(value)
        self.assertEqual(plan['spec']['inputs'],{'references':[],'controls':{'depth':DEPTH}})
        self.assertEqual({item['role'] for item in plan['excluded_materials']},{'source','mask','edges'})

    def test_disabled_depth_is_removed_before_missing_material_lookup(self):
        value = document()
        value['shots'][0].update(conditioning='depth',inputs={'controls':{'depth':'f'*32}},
            constraints=[{'id':'5'*32,'kind':'depth','mode':'off'}])
        plan = self.build(value)
        self.assertEqual(plan['conditioning'],'none')
        self.assertEqual(plan['used_materials'],[])
        self.assertEqual(plan['coverage'][0]['status'],'disabled')

    def test_required_incompatible_or_hard_shape_constraint_fails_before_gpu(self):
        value = document()
        shot = value['shots'][0]
        shot.update(conditioning='depth',inputs={'controls':{'depth':DEPTH,'edges':EDGES}},
                    constraints=[{'id':'5'*32,'kind':'edges','mode':'required'}])
        with self.assertRaises(PlanValidationError) as error: self.build(value)
        self.assertEqual(error.exception.code,'unsupported_required_constraint')
        shot.update(conditioning='edges',constraints=[{'id':'5'*32,'kind':'shape','mode':'required','target_id':HERO}])
        with self.assertRaises(PlanValidationError): self.build(value)

    def test_preferred_unsupported_is_reported_and_target_reference_off_works(self):
        value = document()
        value['entities'][0]['reference_ids'] = [REF]
        value['shots'][0]['constraints'] = [
            {'id':'5'*32,'kind':'depth','mode':'preferred'},
            {'id':'6'*32,'kind':'appearance','mode':'off','target_id':HERO}]
        plan = self.build(value)
        self.assertEqual([item['status'] for item in plan['coverage']],['unsupported','disabled'])
        self.assertEqual(plan['spec']['inputs']['references'],[])
        self.assertIn(REF,[item['id'] for item in plan['excluded_materials']])

    def test_prompt_budget_fails_instead_of_truncating(self):
        value = document()
        value['world_description'] = 'x'*10000
        with self.assertRaises(PlanValidationError) as error: self.build(value)
        self.assertEqual(error.exception.code,'prompt_budget_exceeded')
        with self.assertRaises(PlanValidationError) as error:
            ManualPlanner(token_counter=lambda text:513,prompt_token_limit=512).build(document(),SHOT,
                scene_revision='r1',backend='vace',capabilities=self.capabilities,assets=assets())
        self.assertEqual(error.exception.code,'prompt_token_budget_exceeded')
        self.assertEqual(self.build()['token_budget']['status'],'not_evaluated')

    def test_manual_auto_is_not_a_fake_ai_selection(self):
        value = document(); value['shots'][0]['conditioning']='auto'
        with self.assertRaises(PlanValidationError) as error: self.build(value)
        self.assertEqual(error.exception.code,'ai_selection_required')
        with self.assertRaises(PlannerUnavailable): UnconfiguredAIPlanner().build(value)

    def test_registered_tools_call_existing_service_contracts(self):
        calls = []
        class Edges:
            def submit(self,*args): calls.append(('edges',args)); return {'id':'edge-job'}
        class Edits:
            def submit(self,*args): calls.append(('edit',args)); return {'id':'edit-job'}
        registry = ToolRegistry.for_services(Edges(),Edits())
        self.assertTrue(all(not value['uses_ai'] and not value['requires_gpu'] for value in registry.describe()))
        self.assertEqual(registry.execute('canny.video',{'source':SOURCE,'settings':{'low':50}})['id'],'edge-job')
        self.assertEqual(calls[0][1][1].low,50)
        self.assertEqual(registry.execute('ffmpeg.edit',{'source':SOURCE,'settings':{'mute':True}})['id'],'edit-job')
        self.assertTrue(calls[1][1][2].mute)
        with self.assertRaises(ValueError): registry.execute('arbitrary.import',{})


class OllamaProtocolTests(unittest.TestCase):
    """TEST-ONLY HTTP daemon validates transport; it is not language-model inference."""
    def setUp(self):
        self.calls = []
        self.candidate = {'brief':'The blue-cloaked hero walks without a sword.',
                          'visual_prompt':'A blue-cloaked hero walks through a quiet moonlit street, empty-handed and without a sword.',
                          'negative_prompt':'','entity_ids':[HERO],'conditioning':'none',
                          'explanation':'Use the confirmed current state.',
                          'missing_information':[],'preparations':[],'output_step':None}
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def write(self,value):
                data=json.dumps(value).encode()
                self.send_response(200); self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
            def do_GET(self):
                owner.calls.append((self.path,None))
                self.write({'models':[{'name':'test-protocol-only:1','size':100}]})
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                owner.calls.append((self.path,payload))
                if self.path=='/api/generate': self.write({'done':True})
                else: self.write({'done':True,'model':payload['model'],
                                  'message':{'content':json.dumps(owner.candidate)}})
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True); self.thread.start()
        self.addCleanup(self.close)
        self.planner=OllamaPlanner(f'http://127.0.0.1:{self.server.server_port}', 'test-protocol-only:1',5)

    def close(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(3)

    def build(self,value=None):
        return self.planner.build(value or document(),SHOT,scene_revision='r1',backend='vace',
            capabilities=VaceSkyreelsPlugin().describe(),assets=assets())

    def test_actual_protocol_schema_keepalive_release_and_explicit_director_text(self):
        self.assertTrue(self.planner.status()['available'])
        value=document(); original=deepcopy(value)
        plan=self.build(value)
        self.assertEqual(value,original)
        self.assertTrue(plan['ai'])
        self.assertEqual(plan['planner'],'ollama')
        self.assertEqual(plan['ai_proposal']['explicit_shot_brief'],original['shots'][0]['brief'])
        self.assertTrue(plan['provenance']['explicit_shot_brief_provided_to_ai'])
        self.assertTrue(plan['provenance']['explicit_shot_brief_preserved_in_world'])
        self.assertFalse(plan['provenance']['explicit_shot_brief_preserved'])
        self.assertEqual(plan['provenance']['semantic_adherence'],'not_evaluated')
        self.assertTrue(plan['spec']['prompt'].startswith(self.candidate['visual_prompt']))
        self.assertIn('sword: false',plan['spec']['prompt'])
        chat=next(payload for path,payload in self.calls if path=='/api/chat')
        self.assertEqual(chat['keep_alive'],0); self.assertFalse(chat['stream'])
        self.assertEqual(chat['format']['additionalProperties'],False)
        self.assertEqual(set(chat['format']['required']),{'brief','visual_prompt','negative_prompt','entity_ids',
            'conditioning','explanation','missing_information','preparations','output_step'})
        self.assertIn(original['script'],chat['messages'][1]['content'])
        self.assertEqual(self.calls[-1][0],'/api/generate')
        self.assertEqual(self.calls[-1][1]['keep_alive'],0)
        self.assertTrue(plan['ai_proposal']['model_unloaded_before_generation'])

    def test_auto_uses_real_model_choice_from_feasible_materials(self):
        value=document()
        value['shots'][0].update(conditioning='auto',inputs={'controls':{'depth':DEPTH,'edges':EDGES}})
        self.candidate['conditioning']='depth'
        plan=self.build(value)
        self.assertEqual(plan['spec']['inputs']['controls'],{'depth':DEPTH})
        chat=next(payload for path,payload in self.calls if path=='/api/chat')
        self.assertEqual(set(chat['format']['properties']['conditioning']['enum']),{'none','depth','edges'})

    def test_unknown_entity_or_changed_explicit_condition_rejected_after_unload(self):
        self.candidate['entity_ids']=['9'*32]
        with self.assertRaises(PlanValidationError): self.build()
        self.assertEqual(self.calls[-1][0],'/api/generate')
        self.calls.clear(); self.candidate['entity_ids']=[HERO]; self.candidate['conditioning']='depth'
        with self.assertRaises(PlanValidationError): self.build()
        self.assertEqual(self.calls[-1][0],'/api/generate')
        self.calls.clear(); self.candidate['conditioning']='none'; self.candidate.pop('visual_prompt')
        with self.assertRaises(PlanValidationError): self.build()
        self.assertEqual(self.calls[-1][0],'/api/generate')

    def test_no_download_for_missing_model_and_no_silent_context_cutting(self):
        self.planner.model='not-installed'
        with self.assertRaises(PlannerUnavailable): self.build()
        self.assertFalse(any(path=='/api/chat' for path,_ in self.calls))
        self.planner.model='test-protocol-only:1'; self.calls.clear()
        value=document(); value['script']='large script '*4000
        with self.assertRaises(PlanValidationError) as error: self.build(value)
        self.assertEqual(error.exception.code,'planner_context_budget_exceeded')
        self.assertFalse(any(path=='/api/chat' for path,_ in self.calls))

    def test_required_impossible_never_loads_a_model(self):
        value=document()
        value['shots'][0]['constraints']=[{'id':'5'*32,'kind':'shape','mode':'required'}]
        with self.assertRaises(PlanValidationError): self.build(value)
        self.assertFalse(any(path=='/api/chat' for path,_ in self.calls))

    def test_no_automatic_model_selection_or_remote_endpoint(self):
        self.planner.model=''
        status=self.planner.status()
        self.assertTrue(status['service_available']); self.assertFalse(status['configured'])
        self.assertFalse(status['available'])
        with self.assertRaises(PlannerUnavailable): self.build()
        for url in ('http://example.com:11434','http://127.0.0.1:11434/other','http://user@localhost:11434'):
            with self.assertRaises(ValueError): OllamaPlanner(url)


if __name__=='__main__': unittest.main()

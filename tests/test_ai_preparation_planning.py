"""Planner regressions through a real TEST-only local HTTP daemon.

No Ollama model/GPU inference. HTTP responses are explicitly TEST protocol
fixtures. The materialization test uses an actual CPU Canny/FFmpeg output.
"""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.assets import AssetStore
from core.edge_jobs import EdgeJobs
from core.edit_jobs import EditJobs
from core.media import VideoStreamWriter
from core.model_adapter import Frame
from models.vace_skyreels.plugin import VaceSkyreelsPlugin
from orchestration import OllamaPlanner,PlanValidationError
from orchestration.preparation import run_preparations
from test_ollama_reliability import daemon,MODEL,document,HERO,SHOT

SOURCE,OTHER_SOURCE = 'a'*32,'b'*32


def materials():
    return {ident:{'id':ident,'name':'TEST imported video','role':'source','width':32,'height':48,
                   'frames':5,'fps':10,'duration':.5}
            for ident in (SOURCE,OTHER_SOURCE)}


def proposal(**changes):
    return {'brief':'The traveler walks after losing the sword.',
            'visual_prompt':'A blue-cloaked traveler walks through a quiet street, empty-handed. Soft moonlight, steady camera.',
            'negative_prompt':'','entity_ids':[HERO],'conditioning':'none',
            'explanation':'TEST protocol response; use current confirmed author state.',
            'missing_information':[],'preparations':[],'output_step':None,**changes}


def source_document():
    value = document()
    value['shots'][0]['conditioning']='auto'
    value['shots'][0]['inputs']['source']=SOURCE
    return value


def build(planner,value=None,assets=None):
    return planner.build(value or document(),SHOT,scene_revision='immutable-revision',backend='vace',
        capabilities=VaceSkyreelsPlugin().describe(),settings={'steps':1,'seed':42},assets=assets or materials())


class AiPreparationPlanningTests(unittest.TestCase):
    def test_producer_visual_pattern_is_bounded_and_excludes_json_escape_delimiters(self):
        import re
        from orchestration.prompts import ASCII_PROMPT_PATTERN
        for value in ('A traveler walks, empty-handed.','a'*1400):
            self.assertIsNotNone(re.fullmatch(ASCII_PROMPT_PATTERN,value))
        for value in ('a'*1401,'A quoted "word"','A back\\slash','A line\nbreak','Герой',''):
            self.assertIsNone(re.fullmatch(ASCII_PROMPT_PATTERN,value))

    def test_untranslated_visual_prompt_is_rejected_after_model_release(self):
        with daemon(candidate=proposal(visual_prompt='Герой идёт по улице.')) as (state,url):
            with self.assertRaises(PlanValidationError) as caught:
                build(OllamaPlanner(url,MODEL,5))
            self.assertEqual(caught.exception.code,'invalid_ai_plan')
            self.assertEqual(state['calls'][-1][0],'/api/generate')
            chat = next(body for path,body in state['calls'] if path=='/api/chat')
            self.assertIn('pattern',chat['format']['properties']['visual_prompt'])

    def test_compact_visual_prompt_keeps_active_canon_without_echoing_whole_world(self):
        value=document(); original=deepcopy(value)
        world='UNRELATED_WORLD_BACKGROUND '+('old historical detail '*80)
        value['world_description']=world
        with daemon(candidate=proposal()) as (state,url):
            plan=build(OllamaPlanner(url,MODEL,5),value)
            prompt=plan['spec']['prompt']
            self.assertTrue(prompt.startswith(proposal()['visual_prompt']))
            self.assertIn('sword: false',prompt)
            self.assertIn('cloak: "blue"',prompt)
            self.assertNotIn('UNRELATED_WORLD_BACKGROUND',prompt)
            self.assertNotIn('TEST protocol response',prompt)
            chat=next(body for route,body in state['calls'] if route=='/api/chat')
            self.assertIn(world,chat['messages'][1]['content'])
            self.assertEqual(chat['think'],False)
            self.assertEqual(state['calls'][-1][0],'/api/generate')
            self.assertTrue(plan['ai_proposal']['model_unloaded_before_generation'])
            self.assertFalse(plan['provenance']['explicit_shot_brief_preserved'])
            self.assertTrue(plan['provenance']['explicit_shot_brief_provided_to_ai'])
            self.assertTrue(plan['provenance']['explicit_shot_brief_preserved_in_world'])
            self.assertEqual(plan['provenance']['semantic_adherence'],'not_evaluated')
        self.assertEqual(value['script'],original['script'])
        self.assertEqual(value['entities'],original['entities'])

    def test_measured_budget_repair_preserves_director_negative_and_active_constraints(self):
        value=document()
        value['shots'][0]['constraints']=[
            {'id':'8'*32,'kind':'camera','mode':'preferred','description':'Keep the camera static.'},
            {'id':'9'*32,'kind':'appearance','mode':'off','description':'DISABLED_DESCRIPTION_SENTINEL'}]
        with daemon(candidate=proposal(negative_prompt='AI-proposed negative')) as (state,url):
            planner=OllamaPlanner(url,MODEL,5)
            plan=planner.build(value,SHOT,scene_revision='immutable-revision',backend='vace',
                capabilities=VaceSkyreelsPlugin().describe(),assets=materials(),
                settings={'steps':1,'seed':42,'negative_prompt':'no subtitles, no logos'})
            self.assertEqual(plan['spec']['negative_prompt'],'no subtitles, no logos')
            self.assertEqual(plan['provenance']['negative_prompt_origin'],'director')
            self.assertIn('Keep the camera static.',plan['spec']['prompt'])
            self.assertNotIn('DISABLED_DESCRIPTION_SENTINEL',plan['spec']['prompt'])
            state['candidate']={'visual_prompt':'The blue-cloaked traveler walks empty-handed.',
                                'negative_prompt':'a proposed replacement'}
            repaired=planner.revise_prompt(plan,{'status':'checked','tokens':600,'negative_tokens':5,'limit':512,'fits':False})
            self.assertEqual(repaired['spec']['negative_prompt'],'no subtitles, no logos')
            self.assertIn('sword: false',repaired['spec']['prompt'])
            self.assertIn('Keep the camera static.',repaired['spec']['prompt'])
            self.assertEqual(repaired['prompt_repair']['status'],'real_model_rewrite')
            self.assertEqual(sum(route=='/api/generate' for route,_ in state['calls']),2)
            self.assertEqual(plan['spec']['negative_prompt'],'no subtitles, no logos')

    def test_future_fact_is_not_promoted_to_current_state_for_ai_added_entity(self):
        value=document()
        other='d'*32
        value['entities'].append({'id':other,'kind':'object','name':'Lantern',
                                  'properties':{'lit':True},'reference_ids':[]})
        value['facts'].extend([
            {'id':'e'*32,'entity_id':other,'property':'lit','value':False,'source':'director','story_from':3},
            {'id':'f'*32,'entity_id':other,'property':'lit','value':True,'source':'director','story_from':10}])
        with daemon(candidate=proposal(entity_ids=[HERO,other])) as (state,url):
            plan=build(OllamaPlanner(url,MODEL,5),value)
        self.assertIn('Lantern — lit: false',plan['spec']['prompt'])
        self.assertNotIn('Lantern — lit: true',plan['spec']['prompt'])

    def test_source_only_canny_plan_is_deferred_without_an_executable_sentinel(self):
        steps=[{'id':'contours','tool':'canny.video','source':SOURCE,'settings':{'low':40,'high':90}}]
        with daemon(candidate=proposal(conditioning='edges',preparations=steps,output_step='contours')) as (state,url):
            plan=build(OllamaPlanner(url,MODEL,5),source_document())
            self.assertIsNone(plan['spec'])
            self.assertEqual(plan['status'],'preparation_required')
            self.assertEqual(plan['preparation_request']['output_step'],'contours')
            self.assertEqual(plan['preparation_request']['steps'][0]['source'],SOURCE)
            chat=next(body for route,body in state['calls'] if route=='/api/chat')
            context=json.loads(chat['messages'][1]['content'])
            self.assertIn('edges',context['allowed_conditioning_choices'])
            self.assertIn('canny.video',{value['id'] for value in context['available_preparation_tools']})
            self.assertEqual(context['materials'][0]['id'],SOURCE)
            self.assertEqual(state['calls'][-1][0],'/api/generate')

    def test_tool_selection_and_output_bindings_are_verified_after_actual_http_unload(self):
        cases=[
            proposal(conditioning='edges',preparations=[{'id':'x','tool':'shell.exec','source':SOURCE,'settings':{}}],output_step='x'),
            proposal(conditioning='edges',preparations=[{'id':'x','tool':'canny.video','source':OTHER_SOURCE,'settings':{}}],output_step='x'),
            proposal(conditioning='edges',preparations=[{'id':'x','tool':'canny.video','source':'D:/private.mp4','settings':{}}],output_step='x'),
            proposal(conditioning='edges',preparations=[{'id':'x','tool':'canny.video','source':SOURCE,'settings':{}}],output_step='unknown'),
            proposal(conditioning='source',preparations=[{'id':'x','tool':'canny.video','source':SOURCE,'settings':{}}],output_step='x'),
            proposal(output_step='not-an-output'),
            proposal(output_asset_id='0'*32),
            proposal(entity_ids=['9'*32])]
        for candidate in cases:
            with self.subTest(candidate=candidate),daemon(candidate=candidate) as (state,url):
                with self.assertRaises(PlanValidationError):
                    build(OllamaPlanner(url,MODEL,5),source_document())
                self.assertEqual(state['calls'][-1][0],'/api/generate')

    def test_required_shape_guarantee_fails_before_any_model_chat(self):
        value=source_document()
        value['shots'][0]['constraints']=[{'id':'6'*32,'kind':'shape','mode':'required'}]
        with daemon(candidate=proposal(conditioning='edges')) as (state,url):
            with self.assertRaises(PlanValidationError): build(OllamaPlanner(url,MODEL,5),value)
            self.assertFalse(any(route=='/api/chat' for route,_ in state['calls']))

    def test_disabled_edges_remove_tools_and_never_claim_passed_coverage(self):
        value=source_document()
        value['shots'][0]['constraints']=[{'id':'7'*32,'kind':'edges','mode':'off'}]
        with daemon(candidate=proposal()) as (state,url):
            plan=build(OllamaPlanner(url,MODEL,5),value)
            chat=next(body for route,body in state['calls'] if route=='/api/chat')
            context=json.loads(chat['messages'][1]['content'])
            self.assertNotIn('canny.video',{value['id'] for value in context['available_preparation_tools']})
            self.assertEqual(plan['spec']['inputs']['controls'],{})
            self.assertEqual(plan['coverage'][0]['status'],'disabled')
        steps=[{'id':'contours','tool':'canny.video','source':SOURCE,'settings':{}}]
        with daemon(candidate=proposal(preparations=steps,output_step='contours')) as (state,url):
            with self.assertRaises(PlanValidationError): build(OllamaPlanner(url,MODEL,5),value)

    def test_unused_earlier_preparation_is_rejected_before_any_cpu_submission(self):
        steps=[{'id':'unused','tool':'canny.video','source':SOURCE,'settings':{}},
               {'id':'used','tool':'canny.video','source':SOURCE,'settings':{}}]
        with daemon(candidate=proposal(conditioning='edges',preparations=steps,output_step='used')) as (state,url):
            with self.assertRaises(PlanValidationError): build(OllamaPlanner(url,MODEL,5),source_document())
            self.assertEqual(state['calls'][-1][0],'/api/generate')


class AiPreparationMaterializationTests(unittest.IsolatedAsyncioTestCase):
    async def test_deferred_plan_materializes_only_after_real_registered_canny_output(self):
        with tempfile.TemporaryDirectory() as folder:
            assets=AssetStore(Path(folder)); edges=EdgeJobs(Path(folder),assets); edits=EditJobs(Path(folder),assets,None)
            try:
                source=assets.folder/(SOURCE+'.mp4')
                with VideoStreamWriter(source,32,48,10) as writer:
                    for index in range(5):
                        writer.append(Frame(32,48,bytes([30+index*30])*(32*48*3)))
                assets.add(assets.inspect(SOURCE,source,'Actual input.mp4','source'))
                value=source_document(); original=deepcopy(value)
                steps=[{'id':'edges','tool':'canny.video','source':SOURCE,'settings':{}}]
                with daemon(candidate=proposal(conditioning='edges',preparations=steps,output_step='edges')) as (state,url):
                    planner=OllamaPlanner(url,MODEL,5)
                    pending=await asyncio.to_thread(build,planner,value,assets.items)
                self.assertIsNone(pending['spec'])
                outputs=await run_preparations(pending['preparation_request']['steps'],document=value,
                    shot_id=SHOT,assets=assets,edge_jobs=edges,edit_jobs=edits,contour_export=None)
                actual=outputs['outputs']['edges']
                plan=planner.materialize(pending,value,SHOT,scene_revision='immutable-revision',backend='vace',
                    capabilities=VaceSkyreelsPlugin().describe(),settings={'steps':1,'seed':42},
                    assets=assets.items,output_asset=actual)
                self.assertEqual(plan['status'],'prepared')
                self.assertEqual(plan['spec']['inputs']['controls'],{'edges':actual['id']})
                self.assertNotEqual(actual['id'],'0'*32)
                self.assertNotIn('source',plan['spec']['inputs'])
                self.assertTrue(Path(assets.items[actual['id']]['path']).is_file())
                self.assertEqual(value,original)
            finally:
                await edges.close(); await edits.close()


if __name__=='__main__': unittest.main()

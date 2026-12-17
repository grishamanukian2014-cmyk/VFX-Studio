"""Visual-prompt refinement contract through a TEST-only HTTP daemon.

No real language model, generator or CPU preparation is executed here. The
operation trace below is explicitly test data; real tool runs are evaluated
separately. These tests do not establish semantic or cinematic quality.
"""
from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from models.vace_skyreels.plugin import VaceSkyreelsPlugin
from orchestration import OllamaPlanner,PlanValidationError
from orchestration.planning import canon_suffix
from test_ai_preparation_planning import materials,proposal,source_document,SHOT
from test_ollama_reliability import daemon,MODEL


def materialized_plan(*,tool='ffmpeg.edit',visual=None,director_negative='TEST director: preserve hands'):
    """Compile fixture metadata, without claiming a real prepared asset."""
    document = source_document()
    document['shots'][0]['conditioning'] = 'source'
    candidate = proposal(conditioning='source',visual_prompt=visual or
        'A blue-cloaked traveler walks, empty-handed, via ffmpeg.edit.')
    template = {'id':'c'*32,'version':2,'planner':'ollama','ai':True,'model':MODEL,
        'shot_id':SHOT,'scene_revision':'TEST immutable revision','story_time':4,
        'ai_proposal':candidate}
    planner = OllamaPlanner('http://127.0.0.1:1',MODEL,5)
    plan = planner.materialize(template,document,SHOT,scene_revision=template['scene_revision'],
        backend='TEST metadata only',capabilities=VaceSkyreelsPlugin().describe(),
        settings={'negative_prompt':director_negative},assets=materials())
    # Explicit TEST-only trace: no service was called to execute this operation.
    plan['preparations'] = [{'tool':tool,'settings':{'rotation':90} if tool=='ffmpeg.edit' else {},
                             'status':'completed','reason':'TEST-only trace for detector input'}]
    return plan


class VisualRefinementTests(unittest.TestCase):
    def test_only_markers_of_executed_preparations_trigger_refinement(self):
        examples = (('ffmpeg.edit','The shot was rotated via ffmpeg.edit.'),
                    ('ffmpeg.edit','Rendered through FFMPEG.'),
                    ('canny.video','Canny contours were prepared.'),
                    ('canny.video','Processed with canny.video.'),
                    ('scene.contours','The manifest supplies z-buffer geometry.'))
        for tool,visual in examples:
            with self.subTest(tool=tool,visual=visual):
                plan = materialized_plan(tool=tool,visual=visual)
                self.assertTrue(OllamaPlanner.needs_visual_refinement(plan))
                self.assertFalse(OllamaPlanner.needs_visual_refinement(plan,
                    'A blue-cloaked traveler walks through a quiet moonlit street, empty-handed.'))
                unchanged = deepcopy(plan)
                plan['preparations'] = []
                self.assertFalse(OllamaPlanner.needs_visual_refinement(plan))
                self.assertEqual(unchanged['ai_proposal']['visual_prompt'],visual)

    def test_real_http_clean_rewrite_preserves_canon_and_director_negative_prompt(self):
        source = materialized_plan()
        original = deepcopy(source)
        clean = 'A blue-cloaked traveler walks along a quiet moonlit street, empty-handed. Static camera.'
        with daemon(candidate={'visual_prompt':clean,'negative_prompt':'TEST AI replacement'}) as (state,url):
            planner = OllamaPlanner(url,MODEL,5)
            result = planner.refine_visual_prompt(source)
            self.assertEqual(source,original)
            self.assertEqual(result['spec']['prompt'],clean+canon_suffix(source['shot_brief']))
            self.assertIn('sword: false',result['spec']['prompt'])
            self.assertIn('cloak: "blue"',result['spec']['prompt'])
            self.assertNotIn('ffmpeg',result['spec']['prompt'].lower())
            self.assertEqual(result['spec']['negative_prompt'],source['spec']['negative_prompt'])
            self.assertEqual(result['ai_proposal']['visual_prompt'],clean)
            self.assertEqual(result['prompt_refinement']['status'],'real_model_rewrite')
            self.assertEqual(result['prompt_refinement']['original_visual_prompt'],
                             source['ai_proposal']['visual_prompt'])
            self.assertEqual(result['preparations'],source['preparations'])
            self.assertEqual(state['calls'][-1][0],'/api/generate')
            chat = next(body for path,body in state['calls'] if path=='/api/chat')
            context = json.loads(chat['messages'][1]['content'])
            self.assertEqual(context['already_applied_operations'],
                [{'tool':'ffmpeg.edit','settings':{'rotation':90}}])
            self.assertFalse(chat['think']); self.assertEqual(chat['keep_alive'],0)
            self.assertEqual(context['visible_state']['entities'][0]['properties']['sword'],False)

    def test_ai_negative_prompt_can_be_updated_when_director_did_not_set_one(self):
        source = materialized_plan(director_negative='')
        self.assertEqual(source['provenance']['negative_prompt_origin'],'ai')
        with daemon(candidate={'visual_prompt':'A traveler walks, empty-handed.',
                               'negative_prompt':'distorted hands'}) as (_,url):
            result = OllamaPlanner(url,MODEL,5).refine_visual_prompt(source)
        self.assertEqual(result['spec']['negative_prompt'],'distorted hands')

    def test_invalid_rewrites_are_rejected_after_http_model_unload(self):
        invalid = ('A traveler walks via ffmpeg.edit.', 'Герой идёт по улице.', 'A'*1401)
        for visual in invalid:
            with self.subTest(visual=visual[:40]),\
                 daemon(candidate={'visual_prompt':visual,'negative_prompt':''}) as (state,url):
                with self.assertRaises(PlanValidationError) as caught:
                    OllamaPlanner(url,MODEL,5).refine_visual_prompt(materialized_plan())
                self.assertEqual(caught.exception.code,'invalid_ai_plan')
                self.assertEqual(state['calls'][-1][0],'/api/generate')


if __name__=='__main__': unittest.main()

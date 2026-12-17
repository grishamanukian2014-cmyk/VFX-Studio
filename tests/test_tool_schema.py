"""Typed LLM settings contract checked against the actual preparation validator.

No test calls Ollama, starts a tool job, loads weights, or installs a validator.
Standard JSON Schema integers are mathematical: runtime Python-literal checks
remain stricter and are deliberately exercised instead of asserting otherwise.
"""
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core.edges import CannySettings
from core.video_editor import EditSettings
from orchestration import PlanValidationError
from orchestration.preparation import validate_preparations
from orchestration.tool_schema import preparation_step_schema
from test_scene_geometry import fixture as scene_fixture,CAMERA,CURVE

SOURCE,SHOT = 'a'*32,'b'*32


def branch(tool):
    return next(value for value in preparation_step_schema()['oneOf']
                if value['properties']['tool']['const']==tool)


def document():
    return {'entities':[],'shots':[{'id':SHOT,'entity_ids':[],
        'inputs':{'source':SOURCE,'controls':{},'references':[]},'constraints':[]}]}


MATERIALS = {SOURCE:{'id':SOURCE,'role':'source','width':96,'height':64,'fps':24,'frames':3}}


def validate(tool,settings,*,value=None,source=SOURCE):
    return validate_preparations([{'id':'prepared','tool':tool,'source':source,'settings':settings}],
                                 value or document(),SHOT,MATERIALS)


class ToolSchemaTests(unittest.TestCase):
    def test_only_registered_discriminated_tools_and_closed_objects(self):
        schema = preparation_step_schema()
        self.assertEqual(len(schema['oneOf']),3)
        self.assertEqual({item['properties']['tool']['const'] for item in schema['oneOf']},
                         {'canny.video','ffmpeg.edit','scene.contours'})
        for item in schema['oneOf']:
            self.assertEqual(item['type'],'object')
            self.assertIs(item['additionalProperties'],False)
            self.assertIs(item['properties']['settings']['additionalProperties'],False)
            self.assertEqual(set(item['properties']),{'id','tool','settings','reason','source'})
            self.assertIn('settings',item['required'])

    def test_context_filter_empty_schema_and_fresh_instances(self):
        selected = preparation_step_schema({'ffmpeg.edit'})
        self.assertEqual(len(selected['oneOf']),1)
        self.assertEqual(selected['oneOf'][0]['properties']['tool']['const'],'ffmpeg.edit')
        self.assertEqual(preparation_step_schema([]),{'type':'object'})
        selected['oneOf'][0]['properties']['settings']['properties']['rotation']['enum'].append(45)
        self.assertNotIn(45,branch('ffmpeg.edit')['properties']['settings']['properties']['rotation']['enum'])
        for names in ('ffmpeg.edit',{'arbitrary.shell'}):
            with self.assertRaises(ValueError): preparation_step_schema(names)

    def test_settings_names_match_existing_models_and_audio_is_not_exposed(self):
        canny = branch('canny.video')['properties']['settings']['properties']
        edit = branch('ffmpeg.edit')['properties']['settings']['properties']
        self.assertEqual(set(canny),{field.name for field in fields(CannySettings)})
        self.assertEqual(set(edit),{field.name for field in fields(EditSettings)}-{'mute','volume'})
        self.assertNotIn('mute',edit); self.assertNotIn('volume',edit)
        with self.assertRaises(PlanValidationError): validate('ffmpeg.edit',{'mute':True})
        with self.assertRaises(PlanValidationError): validate('canny.video',{'rotation':90})

    def test_rotation_uses_integer_enum_and_actual_validator_keeps_literal_type(self):
        rotation = branch('ffmpeg.edit')['properties']['settings']['properties']['rotation']
        self.assertEqual(rotation['type'],'integer')
        self.assertEqual(rotation['enum'],[0,90,180,270])
        self.assertEqual(validate('ffmpeg.edit',{'rotation':90})[0]['settings']['rotation'],90)
        for value in ('90',90.0,True,45):
            with self.subTest(value=value),self.assertRaises(PlanValidationError):
                validate('ffmpeg.edit',{'rotation':value})

    def test_source_schema_only_managed_uuid_or_prior_step_alias(self):
        for tool in ('canny.video','ffmpeg.edit'):
            item = branch(tool)
            self.assertIn('source',item['required'])
            alternatives = item['properties']['source']['anyOf']
            valid = lambda text:any(re.fullmatch(option['pattern'],text) is not None for option in alternatives)
            self.assertTrue(valid(SOURCE)); self.assertTrue(valid('step:earlier_1'))
            for text in ('D:/private.mp4','../file','step:../bad','A'*32,'step:',SOURCE+'0'):
                self.assertFalse(valid(text),text)
        with self.assertRaises(PlanValidationError):
            validate('canny.video',{},source='step:not_yet_available')

    def test_canny_ranges_types_and_zero_preserves_original(self):
        properties = branch('canny.video')['properties']['settings']['properties']
        self.assertEqual(properties['low'],{'type':'number','minimum':0,'maximum':2040})
        self.assertEqual(properties['high'],properties['low'])
        self.assertEqual(properties['blur']['enum'],[0,*range(1,32,2)])
        self.assertEqual(properties['aperture']['enum'],[3,5,7])
        self.assertEqual(properties['brightness'],{'type':'integer','minimum':-100,'maximum':100})
        self.assertEqual(properties['fps']['anyOf'][0],{'type':'number','const':0})
        self.assertEqual(properties['long_side']['anyOf'][1],
                         {'type':'integer','minimum':64,'maximum':3840})
        self.assertEqual(properties['end']['anyOf'][1]['maximum'],86400)
        self.assertEqual(validate('canny.video',{'fps':0,'long_side':0})[0]['settings']['fps'],0)
        valid = {'low':0,'high':2040,'blur':31,'sigma':10,'aperture':7,'l2':False,
                 'contrast':.1,'brightness':-100,'clahe':True,'clahe_clip':1,'thickness':9,
                 'close_gaps':5,'invert':True,'long_side':64,'fps':120,'start':0,'end':86400}
        self.assertEqual(validate('canny.video',valid)[0]['settings']['high'],2040)
        for invalid in ({'low':151,'high':150},{'fps':.5},{'blur':2},{'l2':1},{'start':.125}):
            with self.subTest(settings=invalid),self.assertRaises(PlanValidationError):
                validate('canny.video',invalid)

    def test_edit_ranges_and_source_dependent_bounds_remain_runtime_checks(self):
        properties = branch('ffmpeg.edit')['properties']['settings']['properties']
        self.assertEqual(properties['speed'],{'type':'number','minimum':.25,'maximum':4})
        self.assertEqual(properties['crf'],{'type':'integer','minimum':12,'maximum':30})
        self.assertNotIn('maximum',properties['end']['anyOf'][1])
        self.assertEqual(properties['fps']['anyOf'][1]['maximum'],240)
        for field in ('crop_left','crop_top','crop_right','crop_bottom'):
            self.assertEqual(properties[field],{'type':'integer','minimum':0})
        for invalid in ({'crop_left':95},{'end':0},{'speed':0},{'crf':31},{'fps':.5}):
            with self.subTest(settings=invalid),self.assertRaises(PlanValidationError):
                validate('ffmpeg.edit',invalid)

    def test_scene_schema_and_actual_known_camera_frame_contract(self):
        item = branch('scene.contours')
        self.assertNotIn('source',item['required'])
        self.assertEqual(item['properties']['source'],{'type':'null'})
        properties = item['properties']['settings']['properties']
        self.assertEqual(set(properties),{'camera_id','frame','end_frame','contour_ids','line_width'})
        self.assertEqual(properties['frame'],{'type':'integer'})
        self.assertEqual(properties['end_frame'],{'type':'integer'})
        self.assertEqual(properties['line_width'],{'type':'integer','minimum':1,'maximum':9})
        contours = properties['contour_ids']['anyOf'][1]
        self.assertEqual((contours['minItems'],contours['maxItems'],contours['uniqueItems']),(1,1024,True))
        value = document(); value['scene'] = scene_fixture()
        settings = {'camera_id':CAMERA,'frame':1,'end_frame':3,'contour_ids':[CURVE],'line_width':9}
        self.assertEqual(validate('scene.contours',settings,value=value,source=None)[0]['settings'],settings)
        for invalid in ({**settings,'end_frame':3.0},{**settings,'frame':0},
                        {**settings,'camera_id':'f'*32},{**settings,'contour_ids':[]}):
            with self.subTest(settings=invalid),self.assertRaises(PlanValidationError):
                validate('scene.contours',invalid,value=value,source=None)
        with self.assertRaises(PlanValidationError): validate('scene.contours',settings,value=value)


if __name__=='__main__': unittest.main()

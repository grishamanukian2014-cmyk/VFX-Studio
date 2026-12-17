"""Compile explicit director data into the existing generator job contract.

This module does not interpret free-form scripts or load a model. Manual plans
are labelled manual. Story time is independent from edit/generation order.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import uuid


class PlanValidationError(ValueError):
    def __init__(self, message, *, code='invalid_plan', issues=None):
        super().__init__(message)
        self.code, self.issues = code, deepcopy(issues or [])

    def as_dict(self):
        return {'code': self.code, 'detail': str(self), 'issues': deepcopy(self.issues)}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _key(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def resolve_shot(document, shot_id):
    """Return visible selected entities and director-confirmed state at story time."""
    shot = next((value for value in document.get('shots', []) if value['id'] == shot_id), None)
    if shot is None: raise KeyError(shot_id)
    story_time = shot.get('story_time', 0)
    if type(story_time) is not int: raise PlanValidationError('Shot story_time must be an integer')
    by_id = {value['id']: value for value in document.get('entities', [])}
    selected = shot.get('entity_ids', [])
    if len(selected) != len(set(selected)) or any(value not in by_id for value in selected):
        raise PlanValidationError('Shot references an unknown or duplicate entity')
    entities = [deepcopy(by_id[value]) for value in selected]
    state = {entity['id']: deepcopy(entity.get('properties', {})) for entity in entities}
    global_state, active, unconfirmed = {}, [], []
    confirmed = {}
    for fact in document.get('facts', []):
        entity = fact.get('entity_id')
        if entity is not None and entity not in selected: continue
        first, last = fact.get('story_from'), fact.get('story_to')
        if first is not None and story_time < first or last is not None and story_time > last: continue
        if fact.get('source') != 'director':
            unconfirmed.append(fact['id']); continue
        identity = (entity, fact['property'])
        if identity in confirmed and _json(confirmed[identity]['value']) != _json(fact['value']):
            raise PlanValidationError('Contradictory director facts at this story time', code='conflicting_canon',
                issues=[{'entity_id': entity, 'property': fact['property'],
                         'fact_ids': [confirmed[identity]['id'], fact['id']]}])
        confirmed[identity] = fact
        active.append(deepcopy(fact))
        (global_state if entity is None else state[entity])[fact['property']] = deepcopy(fact['value'])
    for entity in entities: entity['properties'] = state[entity['id']]
    return {'id': shot['id'], 'title': shot.get('title', ''), 'story_time': story_time,
            'brief': shot.get('brief', ''), 'world_context': document.get('world_description', ''),
            'style': document.get('style', ''), 'entities': entities, 'global_state': global_state,
            'facts': active, 'unconfirmed_fact_ids': unconfirmed,
            'conditioning': shot.get('conditioning', 'none'),
            'inputs': deepcopy(shot.get('inputs', {})), 'constraints': deepcopy(shot.get('constraints', [])),
            'camera_id': shot.get('camera_id'), 'scene_frame': shot.get('scene_frame')}


def _asset_identity(item):
    result = {name: item.get(name) for name in ('id', 'role', 'width', 'height', 'frames', 'fps', 'sha256')}
    path = item.get('path')
    if path:
        try:
            stat = Path(path).stat()
            result['file_stat'] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns}
        except OSError:
            raise PlanValidationError('Selected material file is unavailable', code='missing_material') from None
    return result


class ConditioningCompiler:
    """Capability-aware selection only; unsupported inputs never reach a worker."""
    def compile(self, brief, *, backend, capabilities, settings=None, assets=None):
        inputs = deepcopy(brief.get('inputs', {}))
        constraints = brief.get('constraints', [])
        coverage, warnings, excluded = [], [], []
        off = {value['kind'] for value in constraints if value['mode'] == 'off' and not value.get('target_id')}
        mode = brief.get('conditioning', 'none')
        if mode == 'auto':
            raise PlanValidationError('Automatic conditioning selection requires the real AI planner; select an explicit mode for a manual plan.',
                                      code='ai_selection_required')
        if mode not in ('none', 'source', *capabilities.get('controls', [])):
            raise PlanValidationError('Selected conditioning is not supported by this backend', code='unsupported_conditioning')
        if mode in off or mode == 'edges' and 'shape' in off:
            warnings.append('Selected conditioning was disabled by the director; no replacement was guessed.')
            mode = 'none'
        selected = {'references': [], 'controls': {}}
        if mode == 'source':
            if not capabilities.get('source'):
                raise PlanValidationError('Backend does not support source video', code='unsupported_conditioning')
            if not inputs.get('source'): raise PlanValidationError('Selected source video is missing', code='missing_material')
            selected['source'] = inputs['source']
            if inputs.get('mask'):
                if not capabilities.get('mask'): raise PlanValidationError('Backend does not support masks')
                selected['mask'] = inputs['mask']
        elif mode != 'none':
            control = inputs.get('controls', {}).get(mode)
            if not control: raise PlanValidationError('Selected control video is missing: ' + mode, code='missing_material')
            selected['controls'][mode] = control
        entity_refs = {}
        for entity in brief.get('entities', []):
            entity_refs[entity['id']] = entity.get('reference_ids', [])
        disabled_appearance = {value.get('target_id') for value in constraints
                               if value['kind'] == 'appearance' and value['mode'] == 'off'}
        references = list(inputs.get('references', []))
        if None not in disabled_appearance:
            for entity, values in entity_refs.items():
                if entity not in disabled_appearance: references.extend(values)
            selected['references'] = list(dict.fromkeys(references))
        if selected['references'] and not capabilities.get('references'):
            raise PlanValidationError('Backend does not support reference images', code='unsupported_conditioning')
        if len(selected['references']) > 8:
            raise PlanValidationError('This job contract supports at most eight reference images')
        if inputs.get('end_frame'):
            if not capabilities.get('end_frame'): raise PlanValidationError('Backend does not support an ending frame')
            selected['end_frame'] = inputs['end_frame']
        if len(selected['controls']) > capabilities.get('max_control_streams', 0):
            raise PlanValidationError('Too many conditioning streams for this backend')
        if selected.get('source') and selected['controls'] and not capabilities.get('source_with_controls'):
            raise PlanValidationError('Backend cannot combine source and controls')
        ids = {value['id'] for value in brief.get('entities', [])}
        fatal = []
        for constraint in constraints:
            kind, level, target = constraint['kind'], constraint['mode'], constraint.get('target_id')
            item = {'id': constraint['id'], 'kind': kind, 'mode': level, 'target_id': target}
            if target and target not in ids:
                raise PlanValidationError('Constraint target is outside this shot')
            if level == 'off':
                item.update(status='disabled', reason='Disabled by the director; this criterion is not claimed as passed.')
                if kind in ('camera','shape') and mode in ('source','depth','edges'):
                    item['reason'] += ' Other active raster guidance still influences composition/geometry.'
                    warnings.append('The backend has no independent '+kind+' switch inside other active raster guidance.')
                if target and kind in ('source', 'depth', 'edges', 'shape', 'camera'):
                    item['reason'] += ' Native raster guidance has no independent per-object off switch.'
                    warnings.append('A targeted off rule does not remove other whole-frame guidance: ' + kind)
            else:
                mechanism = None
                if kind in ('source', 'depth', 'edges') and mode == kind:
                    mechanism = 'source' if kind == 'source' else 'controls.' + kind
                elif kind == 'shape' and mode == 'edges': mechanism = 'controls.edges'
                elif kind == 'appearance' and selected['references']: mechanism = 'references'
                elif kind == 'camera' and mode in ('source', 'depth', 'edges'):
                    mechanism = 'raster conditioning (indirect composition guidance)'
                # Raster guidance does not implement independently addressable
                # hard object geometry/camera/appearance constraints.
                hard_supported = kind in capabilities.get('hard_constraints', [])
                if mechanism is None or level == 'required' and (kind in ('shape','camera','appearance') or target) and not hard_supported:
                    item.update(status='unsupported', reason='No supported mechanism/guarantee for this requirement.')
                    if level == 'required': fatal.append(item)
                else:
                    item.update(status='applied', mechanism=mechanism,
                        reason='Condition is included; visual adherence remains a separate quality check.')
            coverage.append(item)
        if fatal:
            raise PlanValidationError('Required director constraints cannot be fulfilled by this backend',
                                      code='unsupported_required_constraint', issues=fatal)
        used = []
        for role in ('source', 'mask', 'end_frame'):
            if selected.get(role): used.append({'role': role, 'id': selected[role]})
        used.extend({'role': kind, 'id': value} for kind, value in selected['controls'].items())
        used.extend({'role': 'reference', 'id': value} for value in selected['references'])
        used_pairs = {(value['role'],value['id']) for value in used}
        candidates = [{'role': role,'id': inputs[role]} for role in ('source','mask','end_frame') if inputs.get(role)]
        candidates += [{'role':kind,'id':value} for kind,value in inputs.get('controls',{}).items()]
        all_references = references + [value for values in entity_refs.values() for value in values]
        candidates += [{'role':'reference','id':value} for value in dict.fromkeys(all_references)]
        for item in candidates:
            if (item['role'],item['id']) not in used_pairs:
                excluded.append(dict(item, reason='Not needed by the explicitly selected active conditioning.'))
        identities = []
        for item in used:
            if assets is None or item['id'] not in assets:
                raise PlanValidationError('Selected material has not been imported: ' + item['id'], code='missing_material')
            metadata = assets[item['id']]
            if metadata.get('role') != item['role']:
                raise PlanValidationError('Selected material has a different role: ' + item['role'], code='material_role_mismatch')
            identities.append(_asset_identity(metadata))
        spec = {'backend':backend, 'prompt':'', 'negative_prompt':'', 'inputs':selected,
                'width':832, 'height':480, 'frames':81, 'match_source':True, 'fps':16,
                'steps':30, 'guidance':5, 'seed':-1, 'black_generates':True, 'options':{}}
        allowed = set(spec)-{'backend','prompt','inputs'}
        if settings:
            if set(settings)-allowed:
                raise PlanValidationError('Unknown generation settings: ' + ', '.join(sorted(set(settings)-allowed)))
            spec.update(deepcopy(settings))
        self._validate_settings(spec)
        return {'spec':spec, 'conditioning':mode, 'used_materials':used, 'excluded_materials':excluded,
                'asset_identities':identities, 'coverage':coverage, 'warnings':warnings}

    @staticmethod
    def _validate_settings(spec):
        for name, first, last in (('frames',1,10**9),('steps',1,100),('seed',-1,2**53-1)):
            if type(spec[name]) is not int or not first <= spec[name] <= last:
                raise PlanValidationError('Invalid generation setting: ' + name)
        for name, first, last in (('fps',0,240),('guidance',1,20)):
            value = spec[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not first <= value <= last or name=='fps' and value==0:
                raise PlanValidationError('Invalid generation setting: ' + name)
        for name in ('match_source','black_generates'):
            if type(spec[name]) is not bool: raise PlanValidationError(name + ' must be a boolean')
        for name in ('width','height'):
            if spec[name] is not None and (type(spec[name]) is not int or not 16 <= spec[name] <= 1920):
                raise PlanValidationError('Invalid generation setting: ' + name)
        if not isinstance(spec['negative_prompt'],str) or len(spec['negative_prompt'])>10000:
            raise PlanValidationError('Invalid negative prompt')
        if not isinstance(spec['options'],dict) or len(spec['options'])>32:
            raise PlanValidationError('Invalid backend options')
        if any(not isinstance(name,str) or not isinstance(value,(str,int,float,bool))
               or isinstance(value,float) and not math.isfinite(value) for name,value in spec['options'].items()):
            raise PlanValidationError('Backend options must contain finite scalar values')


class ManualPlanner:
    provider = 'manual'

    def __init__(self, *, max_prompt_chars=10000, token_counter=None, prompt_token_limit=None):
        self.max_prompt_chars = max_prompt_chars
        self.token_counter, self.prompt_token_limit = token_counter, prompt_token_limit

    def status(self):
        return {'provider':'manual','available':True,'configured':True,
                'ai':False,'detail':'Uses explicit shot data; does not interpret the raw screenplay.'}

    def build(self, document, shot_id, *, scene_revision, backend, capabilities, settings=None, assets=None):
        brief = resolve_shot(document, shot_id)
        compiled = ConditioningCompiler().compile(brief,backend=backend,capabilities=capabilities,
                                                   settings=settings,assets=assets)
        if not brief['brief'].strip():
            raise PlanValidationError('Describe this shot explicitly; the manual planner does not interpret the screenplay.',
                                      code='shot_brief_required')
        lines = ['Действие: '+brief['brief'].strip()]
        if brief['world_context'].strip(): lines.append('Мир: '+brief['world_context'].strip())
        if brief['style'].strip(): lines.append('Визуальный стиль: '+brief['style'].strip())
        for entity in brief['entities']:
            line = entity['name']
            if entity.get('description'): line += ': '+entity['description']
            lines.append(line)
            for name,value in sorted(entity.get('properties',{}).items()): lines.append('  '+name+': '+_json(value))
        for name,value in sorted(brief['global_state'].items()): lines.append('Состояние мира — '+name+': '+_json(value))
        for constraint in brief['constraints']:
            if constraint['mode'] != 'off' and constraint.get('description'):
                lines.append('Указание режиссёра: '+constraint['description'])
        prompt = '\n'.join(lines)
        if len(prompt)>self.max_prompt_chars:
            raise PlanValidationError('The shot context is too long. Explicitly shorten the shot/context; no text was truncated.',
                                      code='prompt_budget_exceeded')
        token_budget = {'status':'not_evaluated','characters':len(prompt),'limit':self.prompt_token_limit}
        if self.token_counter is not None and self.prompt_token_limit is not None:
            count = self.token_counter(prompt)
            if count>self.prompt_token_limit:
                raise PlanValidationError('The compiled prompt exceeds the actual text encoder token budget.',
                                          code='prompt_token_budget_exceeded')
            token_budget.update(status='checked',tokens=count)
        else:
            compiled['warnings'].append('The native text-encoder token budget has not been measured; character count is not a token guarantee.')
        compiled['spec']['prompt'] = prompt
        return {'version':1,'id':uuid.uuid4().hex,'planner':'manual','ai':False,
                'scene_revision':scene_revision,'shot_id':shot_id,'story_time':brief['story_time'],
                'shot_brief':brief, **compiled, 'token_budget':token_budget,
                'context_key':_key({'spec':compiled['spec'],'assets':compiled['asset_identities']}),
                'provenance':{'script_sha256':_key(document.get('script','')),
                              'script_interpretation':'not_performed_manual',
                              'fact_ids':[value['id'] for value in brief['facts']],
                              'unconfirmed_fact_ids':brief['unconfirmed_fact_ids']}}

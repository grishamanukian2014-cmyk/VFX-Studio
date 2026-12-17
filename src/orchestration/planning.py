"""Structured local-AI planning over real, explicitly registered preparations."""
from copy import deepcopy
import hashlib
import json
import re
import uuid

from .compiler import ConditioningCompiler, PlanValidationError, resolve_shot
from .prompts import ASCII_PROMPT_PATTERN, DIRECTOR_SYSTEM, PROMPT_VERSION, REPAIR_SYSTEM, proposal_schema


def key(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def effective(document,shot_id,entity_ids):
    source = deepcopy(document)
    next(value for value in source['shots'] if value['id']==shot_id)['entity_ids'] = entity_ids
    return resolve_shot(source,shot_id)


def canon_suffix(resolved):
    """Keep explicit effective state visible, separate from the LLM's wording."""
    lines = []
    for entity in resolved['entities']:
        if entity.get('properties'):
            values = '; '.join(name+': '+json.dumps(value,ensure_ascii=False,allow_nan=False)
                               for name,value in sorted(entity['properties'].items()))
            lines.append(entity['name']+' — '+values)
    if resolved['global_state']:
        lines.append('World: '+json.dumps(resolved['global_state'],ensure_ascii=False,allow_nan=False))
    for rule in resolved.get('constraints',[]):
        if rule['mode']!='off' and rule.get('description'):
            lines.append('Director constraint: '+rule['description'])
    return ('\nAuthor state at this story time (must hold):\n'+'\n'.join(lines)) if lines else ''


class DirectorPlanningMixin:
    @staticmethod
    def needs_visual_refinement(plan,visual=None):
        text = visual if visual is not None else plan.get('ai_proposal',{}).get('visual_prompt','')
        markers = set()
        for step in plan.get('preparations',[]):
            name = step['tool']; markers.add(name)
            if name=='canny.video': markers.add('canny')
            elif name=='ffmpeg.edit': markers.add('ffmpeg')
            elif name=='scene.contours': markers.update(('z-buffer','mesh_revision','manifest'))
        return any(re.search(r'(?<!\w)'+re.escape(marker)+r'(?!\w)',text,re.IGNORECASE) for marker in markers)

    def _complete(self,messages,schema):
        from .planners import PlannerReleaseFailed, PlannerUnavailable
        chat_error = None
        size = sum(len(message['content'].encode('utf-8')) for message in messages)
        size += len(json.dumps(schema,separators=(',',':')).encode())
        if size+512+self.output_tokens>self.context_tokens:
            raise PlanValidationError('AI request exceeds the configured context; no text was truncated.',
                                      code='planner_context_budget_exceeded')
        try:
            payload = {'model':self.model,'stream':False,'format':schema,'keep_alive':0,
                       'messages':messages,'options':{'temperature':0,'num_ctx':self.context_tokens,
                                                      'num_predict':self.output_tokens}}
            if self.thinking is not None: payload['think'] = self.thinking
            response = self._request('/api/chat',payload)
        except BaseException as error:
            chat_error = error
            raise
        finally:
            try:
                if self.unload().get('unloaded') is not True:
                    raise PlannerUnavailable('Ollama did not acknowledge model unload')
            except Exception as release_error:
                raise PlannerReleaseFailed(self.model,
                    'Ollama model release was not confirmed; video generation remains blocked until '
                    'release is retried successfully. '+str(release_error)[:1000]) from (chat_error or release_error)
        if response.get('done_reason') in ('length','max_tokens'):
            raise PlanValidationError('Ollama exhausted the output budget; no incomplete plan was accepted.',
                                      code='ai_output_budget_exceeded')
        message = response.get('message')
        if response.get('done') is not True or not isinstance(message,dict) or not isinstance(message.get('content'),str):
            raise PlanValidationError('Ollama returned no complete structured plan',code='invalid_ai_plan')
        try:
            candidate = json.loads(message['content'],parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
        except (ValueError,TypeError) as error:
            raise PlanValidationError('Ollama returned invalid plan JSON',code='invalid_ai_plan') from error
        if not isinstance(candidate,dict): raise PlanValidationError('Expected an AI plan object',code='invalid_ai_plan')
        return candidate,response

    def build(self,document,shot_id,*,scene_revision,backend,capabilities,settings=None,assets=None):
        from .planners import PlannerUnavailable
        from .preparation import preparation_catalog, validate_preparations
        if not self.model: raise PlannerUnavailable('Select an installed Ollama model first.')
        if self.model not in {item['name'] for item in self.list_models()}:
            raise PlannerUnavailable('The selected Ollama model is not installed; no download was attempted.')
        shot = next((value for value in document.get('shots',[]) if value['id']==shot_id),None)
        if shot is None: raise KeyError(shot_id)
        resolved = resolve_shot(document,shot_id)
        catalog = preparation_catalog(document,shot_id,assets or {})
        tool_names = {item.get('id',item.get('tool')) for item in catalog}
        can_edges = bool(tool_names & {'canny.video','scene.contours'}) and 'edges' in capabilities.get('controls',[])
        choices = [shot.get('conditioning','none')]
        if choices==['auto']:
            choices = ['none']
            if resolved['inputs'].get('source'): choices.append('source')
            choices += [kind for kind in capabilities.get('controls',[]) if resolved['inputs'].get('controls',{}).get(kind)]
            if can_edges and 'edges' not in choices: choices.append('edges')
        allowed, failures = [], []
        for choice in choices:
            probe,metadata = deepcopy(resolved),deepcopy(assets or {})
            probe['conditioning'] = choice
            if choice=='edges' and can_edges and not probe['inputs'].get('controls',{}).get('edges'):
                # Feasibility only. This sentinel is never a managed asset or
                # execution spec; a real tool output must replace it first.
                ident = '0'*32
                probe['inputs'].setdefault('controls',{})['edges'] = ident
                metadata[ident] = {'id':ident,'role':'edges'}
            try:
                ConditioningCompiler().compile(probe,backend=backend,capabilities=capabilities,
                                                settings=settings,assets=metadata)
                allowed.append(choice)
            except PlanValidationError as error: failures.append(error)
        if not allowed: raise failures[0] if failures else PlanValidationError('No feasible conditioning choice')
        known = {entity['id'] for entity in document.get('entities',[])}
        active_entities = []
        for entity in document.get('entities',[]):
            try: current = effective(document,shot_id,[entity['id']])['entities'][0]
            except PlanValidationError:
                current = {'id':entity['id'],'name':entity['name'],'state_conflict':True}
            active_entities.append(current)
        selected_materials = set(resolved['inputs'].get('controls',{}).values())
        selected_materials.update(resolved['inputs'].get('references',[]))
        selected_materials.update(value for role in ('source','mask','end_frame') if (value:=resolved['inputs'].get(role)))
        for entity in resolved['entities']: selected_materials.update(entity.get('reference_ids',[]))
        descriptors = [{name:item.get(name) for name in ('id','name','role','width','height','frames','fps','duration')}
                       for ident,item in (assets or {}).items() if ident in selected_materials]
        scene = document.get('scene')
        context = {'script':document.get('script',''),'world_description':document.get('world_description',''),
            'style':document.get('style',''),'shot':deepcopy(shot),'effective_shot_state':resolved,
            'entities_at_story_time':active_entities,'materials':descriptors,
            'generator_capabilities':{name:capabilities.get(name) for name in
                ('name','controls','max_control_streams','source_with_controls','source','mask','references','end_frame')},
            'allowed_conditioning_choices':allowed,'available_preparation_tools':catalog,
            'scene':None if scene is None else {name:scene.get(name) for name in
                ('frame_start','frame_end','fps_num','fps_den')} | {
                    'cameras':[{name:value.get(name) for name in ('id','name','width','height')} for value in scene['cameras']],
                    'contour_ids':[value['id'] for value in scene['contours']]}}
        schema = proposal_schema(allowed,tool_names)
        context_text = json.dumps(context,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        size = (len(DIRECTOR_SYSTEM.encode())+len(context_text.encode())+
                len(json.dumps(schema,separators=(',',':')).encode()))
        if size+512+self.output_tokens>self.context_tokens:
            raise PlanValidationError('The director context exceeds the configured local planner budget. '
                'Select a larger supported context or explicitly segment the script; no text was truncated.',
                code='planner_context_budget_exceeded')
        candidate,response = self._complete([{'role':'system','content':DIRECTOR_SYSTEM},
                                             {'role':'user','content':context_text}],schema)
        if not set(schema['required']).issubset(candidate) or set(candidate)-set(schema['properties']):
            raise PlanValidationError('AI plan has unexpected or missing fields',code='invalid_ai_plan')
        for field,limit in (('brief',6000),('explanation',4000),('visual_prompt',2400),('negative_prompt',1000)):
            if field in candidate and (not isinstance(candidate[field],str) or len(candidate[field])>limit
                    or field!='negative_prompt' and not candidate[field].strip()):
                raise PlanValidationError('Invalid AI field: '+field,code='invalid_ai_plan')
        if not re.fullmatch(ASCII_PROMPT_PATTERN,candidate['visual_prompt']):
            raise PlanValidationError('visual_prompt must use English/ASCII; no untranslated prompt was accepted.',
                                      code='invalid_ai_plan')
        selected = candidate['entity_ids']
        if (not isinstance(selected,list) or len(selected)>128 or any(not isinstance(value,str) or value not in known for value in selected)
                or len(selected)!=len(set(selected)) or not set(shot.get('entity_ids',[])).issubset(selected)):
            raise PlanValidationError('AI removed explicit entities or referenced unknown entities',code='invalid_ai_plan')
        if candidate['conditioning'] not in allowed:
            raise PlanValidationError('AI changed director-selected conditioning',code='invalid_ai_plan')
        missing = candidate.get('missing_information',[])
        if not isinstance(missing,list) or len(missing)>12 or any(not isinstance(v,str) or len(v)>500 for v in missing):
            raise PlanValidationError('Invalid missing_information',code='invalid_ai_plan')
        steps = validate_preparations(candidate.get('preparations',[]),document=document,shot_id=shot_id,assets=assets or {})
        output_step = candidate.get('output_step')
        if steps:
            if output_step!=steps[-1]['id']:
                raise PlanValidationError('output_step must name the final preparation step',code='invalid_ai_plan')
            role = 'source' if steps[-1]['tool']=='ffmpeg.edit' else 'edges'
            if candidate['conditioning']!=role:
                raise PlanValidationError('Prepared output does not match selected conditioning',code='invalid_ai_plan')
            dependencies = {step['id']:step for step in steps}
            needed,current = set(),output_step
            while current is not None:
                needed.add(current)
                source = dependencies[current].get('source','') or ''
                current = source[5:] if source.startswith('step:') else None
            if needed!=set(dependencies):
                raise PlanValidationError('Preparation contains unused operations',code='invalid_ai_plan')
        elif output_step is not None:
            raise PlanValidationError('output_step names no preparation',code='invalid_ai_plan')
        template = {'version':2,'id':uuid.uuid4().hex,'planner':'ollama','ai':True,'model':self.model,
            'scene_revision':scene_revision,'shot_id':shot_id,'story_time':resolved['story_time'],
            'prompt_version':PROMPT_VERSION,'prompt_policy_sha256':key({'system':DIRECTOR_SYSTEM,'schema':schema}),
            'ai_proposal':dict(candidate,canon_mutated=False,model_unloaded_before_generation=True,
                               explicit_shot_brief=shot.get('brief','')),
            'preparation_request':{'steps':steps,'output_step':output_step},
            'context_budget':{'status':'requested_not_verified','requested_context_tokens':self.context_tokens,
                'maximum_output_tokens':self.output_tokens,'input_utf8_bytes_including_schema':size,'template_allowance':512,
                'reason':'Conservative UTF-8 preflight, not an exact model tokenizer/chat-template count.'},
            'ai_runtime':{name:response[name] for name in ('model','created_at','total_duration','load_duration',
                'prompt_eval_count','eval_count','prompt_eval_duration','eval_duration') if name in response}}
        if steps:
            template.update(status='preparation_required',spec=None)
            return template
        return self.materialize(template,document,shot_id,scene_revision=scene_revision,backend=backend,
                                capabilities=capabilities,settings=settings,assets=assets)

    def materialize(self,template,document,shot_id,*,scene_revision,backend,capabilities,settings=None,assets=None,output_asset=None):
        candidate = template['ai_proposal']
        planned = deepcopy(document)
        shot = next(value for value in planned['shots'] if value['id']==shot_id)
        shot['entity_ids'] = list(candidate['entity_ids'])
        shot['conditioning'] = candidate['conditioning']
        if output_asset is not None:
            if candidate['conditioning']=='source': shot['inputs']['source'] = output_asset['id']
            else: shot['inputs'].setdefault('controls',{})[candidate['conditioning']] = output_asset['id']
        resolved = resolve_shot(planned,shot_id)
        compiled = ConditioningCompiler().compile(resolved,backend=backend,capabilities=capabilities,settings=settings,assets=assets)
        compiled['spec']['prompt'] = candidate['visual_prompt'].strip()+canon_suffix(resolved)
        if candidate.get('negative_prompt') and not compiled['spec']['negative_prompt']:
            compiled['spec']['negative_prompt'] = candidate['negative_prompt'].strip()
        result = {'shot_brief':resolved,**compiled,'token_budget':{'status':'not_evaluated'},
            'provenance':{'script_sha256':key(document.get('script','')),
                'fact_ids':[fact['id'] for fact in resolved['facts']],
                'unconfirmed_fact_ids':resolved['unconfirmed_fact_ids']}}
        spec = result['spec']
        result.update(deepcopy(template))
        # Template's pending spec must never replace the real compiled request.
        result['spec'] = spec
        result['status'] = 'prepared'
        result['context_key'] = key({'spec':result['spec'],'assets':result.get('asset_identities')})
        result.setdefault('warnings',[]).extend(candidate.get('missing_information',[]))
        result['warnings'].append('The local AI context was requested; exact tokenizer/template coverage is not verified.')
        result['provenance'].update(script_interpretation='ollama_structured_plan',
            explicit_shot_brief_preserved=not bool(candidate.get('visual_prompt')),
            explicit_shot_brief_provided_to_ai=True,explicit_shot_brief_preserved_in_world=True,
            semantic_adherence='not_evaluated',
            negative_prompt_origin='director' if (settings or {}).get('negative_prompt') else 'ai')
        return result

    def revise_prompt(self,plan,budget):
        """One real bounded repair; the service rechecks the native tokenizer."""
        brief = {name:plan['shot_brief'].get(name) for name in
                 ('brief','story_time','entities','global_state','constraints','style')}
        source = {'visual_prompt':plan['spec']['prompt'],'negative_prompt':plan['spec'].get('negative_prompt',''),
            'effective_shot_state':brief,'measured_tokens':budget,
            'target_tokens':min(400,budget.get('limit',512)-64)}
        schema = {'type':'object','additionalProperties':False,'required':['visual_prompt','negative_prompt'],
            'properties':{'visual_prompt':{'type':'string','minLength':1,'maxLength':1800,'pattern':ASCII_PROMPT_PATTERN,
                                          'description':'English/ASCII scene description only; no software details.'},
                          'negative_prompt':{'type':'string','maxLength':1000}}}
        candidate,response = self._complete([{'role':'system','content':REPAIR_SYSTEM},
            {'role':'user','content':json.dumps(source,ensure_ascii=False,allow_nan=False)}],schema)
        if (set(candidate)!=set(schema['required']) or any(not isinstance(v,str) for v in candidate.values())
                or not candidate['visual_prompt'].strip() or len(candidate['visual_prompt'])>1800
                or not re.fullmatch(ASCII_PROMPT_PATTERN,candidate['visual_prompt']) or len(candidate['negative_prompt'])>1000):
            raise PlanValidationError('Ollama returned invalid prompt repair',code='invalid_ai_plan')
        if self.needs_visual_refinement(plan,candidate['visual_prompt']):
            raise PlanValidationError('Prompt repair mixed tool operations with the visual description.',code='invalid_ai_plan')
        updated = deepcopy(plan)
        updated['spec']['prompt'] = candidate['visual_prompt'].strip()+canon_suffix(plan['shot_brief'])
        if plan['provenance'].get('negative_prompt_origin')!='director':
            updated['spec']['negative_prompt'] = candidate['negative_prompt'].strip()
        updated['prompt_repair'] = {'status':'real_model_rewrite','previous_budget':budget,
                                    'runtime':{name:response.get(name) for name in ('total_duration','eval_count')}}
        return updated

    def refine_visual_prompt(self,plan):
        """Real conditional rewrite of a prompt that leaked executed tool details."""
        resolved = plan['shot_brief']
        context = {'draft':plan['ai_proposal']['visual_prompt'],
            'visible_state':{name:resolved.get(name) for name in
                ('entities','global_state','style','world_context','story_time','constraints')},
            'already_applied_operations':[{'tool':step['tool'],'settings':step['settings']}
                                          for step in plan.get('preparations',[])],
            'negative_prompt':plan['spec'].get('negative_prompt','')}
        system = ('You write ONLY the final visual video prompt after CPU preparation has already finished. '
            'Return JSON visual_prompt and negative_prompt. English ASCII, one paragraph,60-100words. '
            'Describe subjects, current appearance, visible action, framing, lighting and style. '
            'Keep effective state: a lost/absent key means empty hands, not holding a key. '
            'Remove software names, APIs, thresholds, rendering reports, file IDs and processing instructions. '
            'Never say that a video was rotated or edges were prepared. These operations are already baked into the input. '
            'Do not undo any required fact. No tools are available in this stage.')
        schema = {'type':'object','additionalProperties':False,'required':['visual_prompt','negative_prompt'],
            'properties':{'visual_prompt':{'type':'string','pattern':ASCII_PROMPT_PATTERN},
                          'negative_prompt':{'type':'string','maxLength':1000}}}
        candidate,response = self._complete([{'role':'system','content':system},
            {'role':'user','content':json.dumps(context,ensure_ascii=False,allow_nan=False)}],schema)
        if (set(candidate)!=set(schema['required']) or any(not isinstance(value,str) for value in candidate.values())
                or not re.fullmatch(ASCII_PROMPT_PATTERN,candidate['visual_prompt'])
                or len(candidate['negative_prompt'])>1000 or self.needs_visual_refinement(plan,candidate['visual_prompt'])):
            raise PlanValidationError('Visual prompt still contains invalid format or tool operations after rewrite.',code='invalid_ai_plan')
        updated = deepcopy(plan)
        updated['prompt_refinement'] = {'reason':'executed_tool_details_in_visual_prompt',
            'status':'real_model_rewrite','original_visual_prompt':plan['ai_proposal']['visual_prompt'],
            'runtime':{name:response.get(name) for name in ('total_duration','eval_count','prompt_eval_count')}}
        updated['ai_proposal']['visual_prompt'] = candidate['visual_prompt'].strip()
        updated['spec']['prompt'] = candidate['visual_prompt'].strip()+canon_suffix(resolved)
        if plan['provenance'].get('negative_prompt_origin')!='director':
            updated['spec']['negative_prompt'] = candidate['negative_prompt'].strip()
        return updated

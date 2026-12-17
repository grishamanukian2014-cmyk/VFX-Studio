"""Typed producer schemas for the existing preparation allowlist.

These schemas constrain structured model output. The preparation validator is
still authoritative for Python types, managed IDs, selected-shot permissions,
cross-field relationships and source/scene-dependent limits. In particular,
JSON Schema's mathematical ``integer`` also describes 90.0; the runtime keeps
its stricter integer-literal check instead of coercing model responses.
"""

_UUID = r'^[0-9a-f]{32}$'
_ALIAS = r'^[a-z][a-z0-9_]{0,31}$'
_STEP_SOURCE = r'^step:[a-z][a-z0-9_]{0,31}$'
_TOOLS = ('canny.video','ffmpeg.edit','scene.contours')


def _number(first=None,last=None,*,exclusive=False):
    result = {'type':'number'}
    if first is not None: result['exclusiveMinimum' if exclusive else 'minimum'] = first
    if last is not None: result['maximum'] = last
    return result


def _integer(first=None,last=None):
    result = {'type':'integer'}
    if first is not None: result['minimum'] = first
    if last is not None: result['maximum'] = last
    return result


def _original_or_range(kind,last):
    # Zero means preserve the original geometry/FPS; nonzero FPS starts at1.
    return {'anyOf':[{'type':kind,'const':0},
                     {'type':kind,'minimum':64 if kind=='integer' else 1,'maximum':last}]}


def _settings(properties):
    return {'type':'object','additionalProperties':False,'properties':properties}


def _video_source():
    return {'anyOf':[{'type':'string','pattern':_UUID},
                     {'type':'string','pattern':_STEP_SOURCE}]}


def _canny():
    return _settings({
        'low':_number(0,2040),'high':_number(0,2040),
        'blur':{'type':'integer','enum':[0,*range(1,32,2)]},
        'sigma':_number(0,10),'aperture':{'type':'integer','enum':[3,5,7]},
        'l2':{'type':'boolean'},'contrast':_number(.1,4),'brightness':_integer(-100,100),
        'clahe':{'type':'boolean'},'clahe_clip':_number(1,10),
        'thickness':_integer(1,9),'close_gaps':_integer(0,5),'invert':{'type':'boolean'},
        'long_side':_original_or_range('integer',3840),
        'fps':_original_or_range('number',120),'start':_number(0,86400),
        'end':{'anyOf':[{'type':'null'},_number(0,86400,exclusive=True)]}})


def _edit():
    # Audio parameters exist in the editor but are not allowed AI preparations.
    return _settings({
        'start':_number(0,86400),
        'end':{'anyOf':[{'type':'null'},_number(0,exclusive=True)]},
        'speed':_number(.25,4),'long_side':_original_or_range('integer',3840),
        'fps':_original_or_range('number',240),
        'rotation':{'type':'integer','enum':[0,90,180,270],
                    'description':'Integer degrees clockwise; use 90, not a string or 90.0.'},
        'flip':{'type':'boolean'},
        'crop_left':_integer(0),'crop_top':_integer(0),
        'crop_right':_integer(0),'crop_bottom':_integer(0),'crf':_integer(12,30)})


def _scene():
    # The imported manifest defines actual camera IDs/frame ranges. No global
    # frame bounds are invented here; the renderer checks exact scene samples.
    return _settings({
        'camera_id':{'type':'string','pattern':_UUID},
        'frame':_integer(),'end_frame':_integer(),
        'contour_ids':{'anyOf':[{'type':'null'},
            {'type':'array','minItems':1,'maxItems':1024,'uniqueItems':True,
             'items':{'type':'string','pattern':_UUID}}]},
        'line_width':_integer(1,9)})


def preparation_step_schema(tool_ids=None):
    """Return a fresh schema, optionally limited to context-available tools.

    With no available tools the caller must also set preparations.maxItems=0;
    the unused item schema remains a valid object instead of an empty oneOf.
    """
    if isinstance(tool_ids,(str,bytes)):
        raise ValueError('tool_ids must be an iterable of registered tool names')
    selected = set(_TOOLS if tool_ids is None else tool_ids)
    if selected-set(_TOOLS): raise ValueError('Unknown preparation tool schema')
    branches = []
    for tool in _TOOLS:
        if tool not in selected: continue
        properties = {'id':{'type':'string','pattern':_ALIAS},
            'tool':{'type':'string','const':tool},
            'settings':{'canny.video':_canny,'ffmpeg.edit':_edit,'scene.contours':_scene}[tool](),
            'reason':{'type':'string','maxLength':2000}}
        required = ['id','tool','settings']
        if tool=='scene.contours': properties['source'] = {'type':'null'}
        else:
            properties['source'] = _video_source()
            required.append('source')
        branches.append({'type':'object','additionalProperties':False,
                         'required':required,'properties':properties})
    return {'oneOf':branches} if branches else {'type':'object'}

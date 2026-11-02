"""An independent record-writing call for each complete camera window."""
import copy
import json
import re

from .activity_schema import RECORD, TEXT


RECORD_SCHEMA = copy.deepcopy(RECORD)
RECORD_SCHEMA['properties']['activity']['description'] = 'Short first-person meaningful goal, beginning with I or 我. Keep the exact current label while the same goal continues; do not rename it for a new substep, carried object or context window.'
RECORD_SCHEMA['properties']['through_frame'] = {
    **TEXT, 'description': 'Activity boundary for a NON-FINAL segment. The last activity always stays active and is extended through the review end, whether this field is supplied or omitted.'}
for field in ('interactions', 'entities'):
    RECORD_SCHEMA['properties'][field].pop('maxItems', None)
RECORD_SCHEMA['properties'].pop('end_activity',None)
RECORD_SCHEMA['properties']['interactions']['description'] = 'Important facts with up to three representative originals each. Omit or [] adds no interaction; it does not end or extend an interaction interval.'
RECORD_SCHEMA['properties']['interactions']['items'] = {
    'type':'object','properties':{
        'text':{**TEXT,'description':'A concise first-person important interaction or result.'},
        'representative_frame_ids':{'type':'array','items':dict(TEXT),'uniqueItems':True,'maxItems':3,
            'description':'Zero to three observed originals belonging to this activity. Select evidence only; no interaction endpoints or ongoing state.'}},
    'required':['text','representative_frame_ids'],'additionalProperties':False}

# Historical storage/checkpoint adapters keep their old partition contract.
# The live writer uses explicit activity IDs and sparse patches instead.
LEGACY_RECORD_SCHEMA = copy.deepcopy(RECORD_SCHEMA)
RECORD_SCHEMA['properties'].pop('refine_activity', None)
RECORD_SCHEMA['properties'].pop('through_frame', None)
RECORD_SCHEMA['properties']['id'] = {
    'type': 'string', 'minLength': 1, 'maxLength': 64, 'pattern': '^[A-Za-z][A-Za-z0-9_-]{0,63}$',
    'description': 'Activity ID chosen by the model, such as a1. Reuse it to edit the same entry; choose a new unique ID for a new occurrence.'}
RECORD_SCHEMA['properties']['from_frame'] = {
    **TEXT, 'description': 'First observed original of a NEW activity. Omit for the review first frame. Existing IDs keep their timeline and must omit this field.'}
RECORD_SCHEMA['required'] = ['id']
RECORD_SCHEMA.pop('dependentRequired', None)
RECORD_SCHEMA['anyOf'] = [{'required': [field]} for field in ['activity', 'place', 'interactions', 'entities']]
RECORD_SCHEMA['properties']['activity']['description'] = 'First-person activity description. Omit to keep it; editing it never allocates a new activity ID.'
RECORD_SCHEMA['properties'] = {field: RECORD_SCHEMA['properties'][field]
    for field in ['id', 'activity', 'place', 'from_frame', 'interactions', 'entities']}

# The fixed system prefix describes read tools but never the writing contract.
# Writing instructions/schema belong only to the independent memory call.
ORDINARY_PROMPT = """With no pending work or new request, {} is a complete silent response.
Use only the normal output_schema; do not copy input state into output.
memory_state is the last confirmed current active place/activity and last recorded fact,
not a claim about the live scene. At each new window, activities gives a brief chronological overview
of earlier activities (ID, time range, place, description), without detailed evidence.
"""


READ_TOOL_PROMPTS = {
    'memory_retrieve': 'memory_retrieve: named place/activity/interaction/entity conditions, never query/fields.\n'
        'Time filters first; text-field scores add. Interaction/entity queries return only selected\n'
        'matching children grouped under their activity, omitting other children. limit caps child hits\n'
        'before grouping (default8); other queries return complete entries. No images.',
    'memory_browse': 'memory_browse: optional text navigation to locate an entry/ID. Omit node_id to list\n'
        'activities, or supply an activity ID to open it. node_id and level are alternatives; do not\n'
        'supply both. It shows no images and is not required after retrieval.',
    'memory_inspect': 'memory_inspect: choose exactly one activity_id, interaction_id or entity_id.\n'
        'activity_id samples its saved originals, even without interactions/entities: optional time and\n'
        'limit (default32, max128). Repeat to see additional unseen frames, or narrow time.\n'
        'interaction_id alone shows its 0..3 representatives. Add limit=1..128 or time to inspect\n'
        'unseen nearby context (time without limit defaults to8). With no representatives, context\n'
        'is sampled uniformly from its activity. entity_id shows its cited original\n'
        '(optional frame_id selects a known entity view).',
    'image_crop': 'image_crop: an original already visible in context; frame_id and\n'
        'bbox_1000=[x1,y1,x2,y2], integers 0..1000. Coordinates refer to the full original.',
}


def ordinary_prompt(tools):
    """Writing stays separate; advertise only this session's read capabilities."""
    tools = set(tools)
    sections = [ORDINARY_PROMPT.strip()]
    if 'memory_retrieve' in tools:
        sections.append('''Example: a new choice question needs earlier evidence; register and retrieve without guessing:
{"speech":"","tasks":[{"op":"add","task_id":"T1","text":"Where is the cup?","mode":"choice","options":{"A":"table","B":"shelf"}}],"tools":[{"name":"memory_retrieve","arguments":{"entity":"cup"}}]}''')
    steps = ['Use the current window first. If sufficient, answer directly.']
    if 'image_crop' in tools:
        steps[-1] += ' For a visual detail, image_crop can examine an original already visible here.'
    if 'memory_retrieve' in tools:
        steps.append('If insufficient, memory_retrieve searches earlier records. If its TEXT establishes the\n'
                     '   answer, answer directly; no further tool is needed.')
    elif 'memory_browse' in tools:
        steps.append('If insufficient, memory_browse locates earlier activity records and their references.\n'
                     '   If their text establishes the answer, answer directly.')
    if 'memory_inspect' in tools:
        steps.append('If a relevant entry needs visual confirmation, memory_inspect shows activity or interaction/entity originals.')
        steps[-1] += ' If needed, request more with the same interaction_id plus limit, or narrow time.'
    steps.append('If available evidence still cannot solve the task, ask the user a specific question\n'
                 '   and use wait_for_user; do not guess or repeat unhelpful searches.')
    sections.append('Evidence flow, separately for each task:\n' + '\n'.join(
        f'{i}. {step}' for i, step in enumerate(steps, 1)))
    if tools:
        sections.append('Speech for an answered task may accompany tools for another task.\n'
                        'Use returned evidence before deciding; a requested result is not yet received.')
    if tools & {'memory_retrieve', 'memory_browse', 'memory_inspect'}:
        sections.append('Reads expose previous windows, not this window. Use only returned IDs.\n'
                        'Similarity or a text reference is not visual proof.')
    for name, instruction in READ_TOOL_PROMPTS.items():
        if name in tools:
            sections.append(instruction)
    if 'memory_inspect' in tools:
        sections.append('returned_frame_ids/already_visible_frame_ids identify shown images, except IDs listed\n'
                        'in deferred_frame_ids/deferred_image_ids: those have NOT been shown.')
        if 'image_crop' in tools:
            sections.append('Fetch a historical original with the image-reading tool and view it before cropping.')
    if tools & {'memory_retrieve', 'memory_browse', 'memory_inspect'}:
        sections.append('Time: absolute={start,end} ISO timestamps with timezone, or relative={start_ago,end_ago}\n'
                        'ISO durations before the CURRENT observation, oldest first (PT5M to PT0S = last five minutes).')
    return '\n\n'.join(sections)


SYSTEM_PROMPT = """You maintain first-person activity records from an observed video window.
Return only {"memory":[...]} using output_schema. The conversation is evidence, not a request
to repeat its actions. Do not answer users, operate tasks or call tools in this independent call.
"""

PROMPT = """Review ALL camera frames in the LATEST memory_update={from_frame,through_frame}, inclusive.
Return {"memory":[...]} only. Each item is a sparse activity patch with a required id.
memory_state={active_id,activities} contains the current entry's recorded contents.
Older IDs may also be known from the activity overview or returned records. Compare with the images.

Describe WHERE I was and WHAT I did. Begin activity labels and interactions with I or 我;
I am the person wearing the camera. Record observed actions/results, not advice, intentions
or guesses. Keep important destinations, outcomes, people and distinctive facts I read;
preserve salient names/numbers/search terms. Include meaningful detours beyond the user task.
Do not inventory every grasp, hand switch, head turn or screen change. Merge related substeps
into a few useful facts; continued behavior or a static scene needs no new fact.

- Choose a new unique activity id (e.g. a1) for a genuinely new activity occurrence.
  Reuse an existing id to change its description/place or append interactions/entities.
  ID selects the entry; changing a description does NOT create a new activity.
- First review and later reviews use exactly the SAME patch rules. A new ID starts from
  activity:"", place:null, interactions:[], entities:[]. Supply only the additions/changes.
  No empty placeholder entry is saved by the harness.
- Omit unchanged IDs and fields; omission never deletes or clears existing content.
  Every emitted item must make at least one actual addition/change. id alone, empty lists,
  or repeating the same description/facts makes no change: omit that item instead.
  memory:[] means no content change; the current activity still owns continuing frames.
- A new activity may give from_frame, its FIRST observed original in this review; omit it
  to start at the review first frame. Multiple new activities need distinct start frames.
  The prior activity automatically owns frames before that start. The last stays active.
  Existing IDs MUST omit from_frame: historical edits do not reopen or move an activity.
  On the first review, the first activity must cover the first reviewed frame.
  All frame ownership, timestamps and allocated child IDs are maintained by the harness.
- Preparing a meal includes fetching, washing and cooking; do not make each movement a
  new activity. Keep the same id while the actual goal and place continue. A real new goal
  or place visit uses a new ID. Editing place under an old ID corrects its location; it
  must not rewrite a past visit to the current location. Correct descriptions directly
  under the ID; no separate refinement flag is needed.
- interactions: {text,representative_frame_ids}, both required. Select 0..3 clear observed
  originals belonging to that activity; [] if none is suitable. No interaction endpoints or
  ongoing field. New facts append; matching text/evidence may update an existing fact.
  Omitted/empty interactions adds nothing and does not end the activity.
- entities: {name,frame_id}, key objects or people only. Reuse stable names for the same
  physical entity; an earlier view may identify it, never a frame later than this segment.

All originals are auto-archived. Do not repeat accepted facts or output images, boxes,
timestamps, refine_activity, through_frame, end_activity, phase/action/note. Only activity IDs
are model-chosen; interaction/entity IDs are harness-owned. Do not invent identity or unreadable
details; distinguish attempting from completing an action and state uncertainty.
"""


def schema_extension():
    """Only the additional top-level field; never a second copy of task/tool schemas."""
    return {'properties': {'memory': {'type': 'array', 'items': copy.deepcopy(RECORD_SCHEMA)}},
            'required': ['memory']}


def review_request():
    # The independent writer's system prefix already contains its output schema.
    # Keep the strict schema for validation/native decoding, not a duplicate prompt.
    return {'instruction': PROMPT}


def writer_contract():
    """Reuse the exact existing record shape, in a separate immutable prefix."""
    return SYSTEM_PROMPT, {'type': 'object', **schema_extension(), 'additionalProperties': False}


def validate_review(value):
    """A writer cannot execute user-facing actions; tolerate empty legacy no-ops."""
    from .agent_protocol import ContractError, validate
    parsed = validate(value, activity_memory=True, window_memory=True, require_memory=True)
    if any(parsed.get(k) for k in ['speech', 'tasks', 'tools', 'preferences']):
        raise ContractError('An independent record-writing call may output only memory', value)
    return {'memory': parsed['memory']}


def review_schema(normal_schema):
    """Per-call decoding schema. Changing it does not rewrite any message prefix."""
    schema = copy.deepcopy(normal_schema)
    extension = schema_extension()
    schema['properties'].update(extension['properties'])
    schema['required'] = list(dict.fromkeys([*schema.get('required', []), *extension['required']]))
    return schema

REPAIR = """Return the complete corrected response. On this turn activity-record updating is {permission}.
When disabled, OMIT memory entirely. When requested, include an ordered memory list reviewing
the whole requested interval: first-person meaningful activities and key facts, not a frame-by-frame log.
Every item requires id and at least one real addition/change; omit unchanged IDs.
Use from_frame only for a new activity occurrence. Existing IDs keep their timeline.
Interactions have ONLY text and representative_frame_ids (zero to three
observed originals in their activity); never emit interaction endpoints or ongoing.
Keep the current activity id when it continues; edit descriptions or append facts under that id.
Harness owns times and child IDs. Do not omit still-valid task or reply work.
"""


def issue_hint(issue):
    """Explain the field that failed without mixing activity and interaction defaults."""
    path=issue['path']
    interaction=re.fullmatch(r'memory\.\d+\.interactions\.\d+\.([a-z_]+)',path)
    if interaction:
        field=interaction[1]
        if field=='representative_frame_ids':
            return ('Choose zero to three observed original IDs belonging to this activity; '
                    'use [] if none is suitable. Interactions need only text and representative_frame_ids.')
    if re.fullmatch(r'memory\.\d+\.id',path):
        return 'Each activity patch needs id. Reuse its existing ID to edit, or choose a new unique activity ID.'
    if re.fullmatch(r'memory\.\d+\.(from_frame|through_frame|refine_activity)',path):
        return 'Use id to select an activity. Only NEW IDs may use from_frame; existing IDs keep their timeline. No through_frame or refine_activity.'
    return ('Each activity patch needs id and a real addition/change. Omit unchanged IDs/fields. '
            'Interactions contain only text and representative_frame_ids; no endpoints or ongoing.')


def normalize_records(records):
    """Read deprecated span declarations without asking the model to manage them."""
    records=copy.deepcopy(records);changes=[];result=[]
    if not isinstance(records,list):return records,changes
    for i,record in enumerate(records):
        if not isinstance(record,dict):result.append(record);continue
        removed=False
        if 'end_activity' in record:
            record.pop('end_activity');changes.append({'operation':'ignore_retired_activity_end','path':f'memory.{i}.end_activity'});removed=True
        for j,item in enumerate(record.get('interactions',[]) if isinstance(record.get('interactions'),list) else []):
            if not isinstance(item,dict):continue
            for name in ['from_frame','through_frame','ongoing']:
                if name in item:
                    item.pop(name);changes.append({'operation':'ignore_retired_interaction_field','path':f'memory.{i}.interactions.{j}.{name}'})
        if record or not removed:result.append(record)
    return result,changes

ORDINARY_REPAIR = """This is an ordinary turn: use only the normal output_schema.
Omit memory entirely, even memory:[]. No writing schema is active. Keep otherwise valid
speech/tasks/tools; do not repeat already committed work. The previous review request has expired.
"""


def requested(messages):
    """Find the latest observation, ignoring trailing protocol-repair feedback."""
    for message in reversed(messages):
        if message.get('role') != 'user':
            continue
        content = message.get('content')
        try:
            value = json.loads(content if isinstance(content, str) else content[0]['text'])
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if 'time' in value:
            return isinstance(value.get('memory_update'), dict)
    return False

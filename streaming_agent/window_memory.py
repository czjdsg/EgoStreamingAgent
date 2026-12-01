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
Use the normal output_schema for observations; a top-level output_schema supplied by the harness
in the latest user message applies only to that request. Do not copy input state into output.
At each new window, activities gives a brief chronological overview of earlier activities
with their IDs, descriptions and time ranges.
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
        sections.append('''In this example, the visible frames in the current window have been checked and
the needed evidence is missing. Register the new choice question and retrieve.
{"tasks":[{"op":"add","task_id":"T1","text":"Where is the cup?","mode":"choice","options":{"A":"table","B":"shelf"}}],"tools":[{"name":"memory_retrieve","arguments":{"entity":"cup"}}]}''')
    steps = ['First check the video frames already in the current context window. When looking back, '
             'check frames from earlier turns that are still in this window and use their timestamps '
             'to find the requested information. If the available evidence is sufficient, answer directly.']
    if 'image_crop' in tools:
        steps[-1] += ' For a visual detail, image_crop can examine an original already visible here.'
    if 'memory_retrieve' in tools:
        steps.append('Use memory_retrieve to search earlier windows only if the evidence is still insufficient '
                     'after checking the current window. If the returned text establishes the answer, answer directly.')
    elif 'memory_browse' in tools:
        steps.append('Use memory_browse to locate earlier records and references only if the evidence is still '
                     'insufficient after checking the current window. If their text establishes the answer, answer directly.')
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


PROMPT = """Write first-person activity records from this camera window. Review all camera frames
between review_range.from_frame and review_range.through_frame, inclusive. The conversation is
evidence for this review. Do not answer users, operate tasks or call tools in this request.
Return one JSON object with records following output_schema. Each item is an activity patch with a required id.
recorded_activity contains the current activity ID and its recorded contents.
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
  records:[] means no content change; the current activity still owns continuing frames.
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


HANDOFF_PROMPT = """Partition this window into first-person activities for the next window.
Review the original camera frames in review_range in chronological order. Return a short
activity label and from_frame for each new activity, in time order. The harness assigns IDs.
Use the first observed frame of the new activity as its boundary. Each boundary owns
the following frames up to the next boundary; the last activity continues into the next window.
Merge consecutive substeps of the same meaningful goal. Omit the recorded activity while
it continues. Return an empty records list if it continues through the whole window.
If no activity has been recorded,
the first new activity must start at the first frame. Use distinct starts for new ids.
Describe what I am actually doing. Return only the segmentation using output_schema."""


ARCHIVE_PROMPT = """Archive observations for the activity in activity_scope and its shown frames.
Record the place if observed, important first-person interactions, and distinctive entities.
Preserve legible names, numbers and outcomes. Combine related substeps into useful facts.
Choose only displayed frame IDs as representative frames and entity references.
The harness associates all details with activity_scope.id. Return {} when nothing merits
adding. Follow output_schema and use the activity and its exact time span as context."""


def review_request(*, thinking=False, stage=None):
    from .prompt_schema import display_schema

    instruction, schema = writer_contract(stage)
    if thinking:
        from .thinking import output_schema
        schema = output_schema(schema)
    return {'instruction': instruction, 'output_schema': display_schema(schema)}


def writer_contract(stage=None):
    """The user-only instructions and the corresponding native schema."""
    props = RECORD_SCHEMA['properties']
    if stage == 'archive':
        details = copy.deepcopy({key: props[key] for key in ('interactions', 'entities')})
        details['place'] = {**TEXT, 'description': 'Observed location. Omit if uncertain.'}
        return ARCHIVE_PROMPT, {
            'type': 'object',
            'properties': details,
            'additionalProperties': False,
        }
    if stage == 'handoff':
        instruction = HANDOFF_PROMPT
        record = {
            'type': 'object',
            'properties': {
                'activity': {**TEXT, 'description': 'Short first-person description of the activity.'},
                'from_frame': {**TEXT, 'description': 'First displayed original of this new activity.'},
            },
            'required': ['activity', 'from_frame'],
            'additionalProperties': False,
        }
    elif stage is None:
        instruction, record = PROMPT, RECORD_SCHEMA
    else:
        raise ValueError('Unknown window review stage')
    return instruction, {
        'type': 'object',
        'properties': {'records': {'type': 'array', 'items': copy.deepcopy(record)}},
        'required': ['records'],
        'additionalProperties': False,
    }


def validate_review(value, stage=None):
    from .agent_protocol import ContractError
    from .protocol_errors import describe_issues, schema_issues

    issues = schema_issues(writer_contract(stage)[1], value)
    if issues:
        raise ContractError(describe_issues(issues), value, issues)
    return value


def validate_archive_frames(details, frame_ids):
    cited = {item['frame_id'] for item in details.get('entities', [])}
    cited.update(fid for item in details.get('interactions', []) for fid in item['representative_frame_ids'])
    if invalid := sorted(cited.difference(frame_ids)):
        raise ValueError(f"Use only original frames displayed in this activity segment. Invalid IDs: {', '.join(invalid)}")


def review_repair(error, output):
    return {
        'error': str(error), 'issues': getattr(error, 'issues', []),
        'rejected_output': output if output is not None else getattr(error, 'rejected_output', None),
        'instruction': 'Return the complete corrected object using the same output_schema.',
    }


RETIRED_FIELDS = frozenset({'memory', 'memory_update', 'memory_state', 'memory_request'})


def activity_briefs(entries):
    briefs = []
    for entry in entries or []:
        brief = {'id': entry['id'], 'activity': entry['activity']}
        if 'time' in entry:
            brief['time'] = copy.deepcopy(entry['time'])
        briefs.append(brief)
    return briefs


def migrate_history(history):
    """Read older checkpoints without replaying their retired prompt fields."""
    for turn in history.turns:
        for message in turn['messages']:
            content = message['content']
            if message['role'] == 'user' and content and isinstance(content, list):
                block = content[0]
                try:
                    value = json.loads(block['text'])
                except (KeyError, ValueError):
                    continue
                obsolete = RETIRED_FIELDS & value.keys()
                if not obsolete and not ('activities' in value or 'resume' in value):
                    continue
                if 'memory' in value:
                    value['profiles'] = value['memory']
                if 'activities' in value:
                    value['activities'] = activity_briefs(value['activities'])
                if value.get('resume'):
                    value.pop('recent_dialogue', None)
                block['text'] = json.dumps({k: v for k, v in value.items()
                    if k not in obsolete}, ensure_ascii=False, sort_keys=True)
            elif message['role'] == 'assistant':
                try:
                    value = json.loads(content)
                except ValueError:
                    continue
                if isinstance(value, dict) and RETIRED_FIELDS & value.keys():
                    message['content'] = json.dumps({k: v for k, v in value.items()
                        if k not in RETIRED_FIELDS}, ensure_ascii=False)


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

ORDINARY_REPAIR = """Use only the normal output_schema. Keep otherwise valid speech, tasks and tools.
Do not repeat already committed work.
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

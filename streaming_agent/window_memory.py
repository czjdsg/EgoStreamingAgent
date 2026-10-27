"""One foreground review at context retirement, with a stable system prefix."""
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

# The fixed system prefix describes read tools but never the writing contract.
# A requested retirement review adds the writing instructions/schema to that
# observation only, preserving the system prefix and ordinary input shape.
READ_PROMPT = """Earlier-record tools:
memory_retrieve searches by place, activity, interaction, entity and/or time. Use the named
conditions in its schema, not query or fields. It returns complete activity entries with
their interactions, entities and evidence references, without images.
memory_browse lists activities or opens a supplied activity ID to see its interactions.
memory_inspect shows up to three selected originals (representative_frame_ids) for an interaction_id, or a cited
view for an entity_id. Use only IDs actually supplied in state or tool results.
memory_expand obtains additional activity-context frames near the interaction's representatives
when those views are insufficient. They are context, not a model-labelled event interval.
image_crop examines an original already visible in the current context.
Only returned_frame_ids and already_visible_frame_ids have shown images; deferred_frame_ids
have not. Inspect or expand an original before cropping it. A text reference is not an image.
Time uses the absolute ISO timestamps or relative ISO durations defined in the tool schema.
Relative time is measured from the current observation. Similarity is relevance, not proof
of identity or of a first/last occurrence. Check the evidence and temporal relation.
"""

ORDINARY_PROMPT = """Use the normal output_schema for ordinary speech, tasks and tools.
With no pending work or new user request, {} is a complete silent response.
Do not add top-level output fields absent from that schema. Only the LATEST observation
may provide memory_request.output_schema_extension; merge its properties/required fields
into the normal schema for THAT response only. Earlier requests do not change a later schema.
tasks describes the current tasks. memory_state describes the last confirmed current active
state: current place/activity, stored counts and last_interaction (an already recorded fact,
not an ongoing interval). Compare it with the new images; do not repeat unchanged facts.
At the beginning of each new window, activities gives a brief chronological overview of the
earlier activities: ID, time range, place and activity description only. It includes no
interaction/entity details or images. Use it to understand what happened and choose where to
look. If the current window, this overview and other supplied text do not solve the current
task, retrieve the needed earlier records. Input state is not an output to copy back.
Before any actual user request, leave tasks empty; observations alone are not user tasks.

""" + READ_PROMPT

PROMPT = """Update the current active state and the observed activity records for THIS RESPONSE ONLY.
Apply memory_request.output_schema_extension to the normal output_schema. Include the required
memory array alongside any valid speech/tasks/tools; other fields keep their normal meanings.
An earlier update never permits writing on a later ordinary observation.

Describe WHERE I was and WHAT I did, with key interactions and entities.
Use first-person narration: activity and interaction text describe what I do/did (\"I ...\" / \"我……\").
I am the person wearing the camera; do not narrate as an observer (\"the wearer/person ...\").
Do not confuse your advice, the user's request, an intention or a guess with an action I completed.
Start activity labels with I or 我 too, e.g. "I prepare dinner", not "preparing ingredients".

Only the LATEST observation with memory_update={from_frame,through_frame} requests writing.
Use the SAME response for the requested records and any speech/tasks/tools.
Review ALL camera frames in that inclusive interval, already retained in this conversation.
memory_state appears only on the first turn of a window and on a requested update, including
if that turn is a tool receipt. It describes the last confirmed current active state; compare
it with the observed interval. Do not echo its IDs or an old update request.

REQUESTED UPDATE: include memory as an ordered list of incremental activity patches.
First initialize place (null only if truly unknown) and activity. Omit unchanged fields later.
Keep one meaningful everyday activity across its substeps. New activity or place starts a
new segment only at an actual change. Reuse the exact continuing activity label; use
refine_activity:true only to improve the description of the SAME activity in the SAME place.
Choose the everyday goal rather than the movement: preparing dinner contains fetching,
washing, cutting and cooking. A new object in my hand does not create a new overall activity.
Do not rename an activity just because a new context window begins.
Every non-final patch MUST give through_frame, its segment's LAST observed camera frame.
The next segment begins at the next reviewed frame. The final through_frame may be omitted
and never ends the last activity: harness always extends that activity through the review end
and keeps it active for the next update. Do not output end_activity. The harness starts the next activity segment at the
NEXT observed frame after that end; the boundary frame belongs to the preceding segment.
The harness calculates segment starts, times and stable IDs. Do not put timestamps in memory.
If the active activity simply continues with no new useful fact, memory:[] extends it.
Do not create a new activity at a window boundary. Do not repeat already recorded facts.
At the next update, first continue the supplied current activity when it is still happening:
omit unchanged place/activity and add only new interactions/entities. Use a different activity
label only for an actual goal change; refine_activity:true corrects the SAME activity label.

Select facts a person would later want to recall: where I went, what I accomplished or changed,
important decisions, things I obtained/left and their destinations, significant people, and
distinctive information I actually read or searched for. Preserve an exact search term, name,
number or instruction when it is salient; do not replace it with \"I used my phone\".
Merge related continuous actions into a few meaningful interactions with an observed span.
Do not inventory every grasp, hand switch, head turn, step, shelf item, brand or screen change.
Record my whole experience, not only progress on the current user task: keep an independent
meaningful detour or changed location too. Do not omit it just because it is unrelated to that task.
Distinguish attempting, loosening, removing and installing; claim completion only when the
images actually show the outcome, never merely because your earlier advice described that step.
A static scene or continued action needs no new fact. Avoid generic \"looking around\" labels
when a concrete activity is evident. Track actual location changes; do not keep a store label
after I enter a car. Describe uncertainty rather than inventing a goal or unreadable detail.

Each interaction has ONLY {text,representative_frame_ids}; both fields are required.
Do not output interaction from_frame, through_frame or ongoing. Select zero to THREE
observed original frame IDs belonging to this activity. Pick clear, semantically useful evidence
of the important action, object state or outcome, avoiding redundant views. Use [] when no
suitable visual evidence exists. Omit already recorded facts; reused evidence and the same text
can identify an update to the same fact. Otherwise new interactions append to the current activity.
Do not add an interaction merely to acknowledge new frames. All originals remain auto-archived;
these IDs select evidence references only, never control image storage or visual embedding.
Omitting interactions or writing interactions:[] adds no fact and never closes the activity.
entities are {name,frame_id}; a prior observed frame may
identify the SAME entity across activities, but never cite a frame later than this segment:
only key objects or people with a useful evidence frame, not every visible object. People are
valid entities, but do not invent their identity. All original frames are archived automatically.
Do not make every display, brand, weather view or changed screen into a new entity. Keep stable
names for the same physical object; the contents of its display are facts, not new objects.
Inside memory entries, never output image data, boxes, time values, record/entity IDs,
phase/action/note, or memory tools for writing. The memory list is the sole record-update entrance. Do not repeat already
accepted records. Continue the current tasks normally when records are being updated.

"""


def schema_extension():
    """Only the additional top-level field; never a second copy of task/tool schemas."""
    return {'properties': {'memory': {'type': 'array', 'items': copy.deepcopy(RECORD_SCHEMA)}},
            'required': ['memory']}


def review_request():
    return {'instruction': PROMPT, 'output_schema_extension': schema_extension()}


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
Non-final segments require through_frame. The LAST activity always remains active and extends
to the review end. Interactions have ONLY text and representative_frame_ids (zero to three
observed originals in their activity); never emit interaction endpoints or ongoing.
Keep the current activity when it continues; append new facts/entities without renaming it.
Harness owns times, activity starts and record IDs. Do not omit still-valid task or reply work.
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
    if re.fullmatch(r'memory\.\d+\.through_frame',path):
        return ('This is an ACTIVITY segment end: every non-final activity needs an observed endpoint; '
                'the final activity is always extended by harness and remains active.')
    return ('This turn requests activity records. Interactions contain only text and '
            'representative_frame_ids; no endpoints or ongoing. The last activity remains active.')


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

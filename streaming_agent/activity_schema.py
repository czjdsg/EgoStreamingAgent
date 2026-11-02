"""Small, image-free intentions for a place/activity journal."""
import copy

MAX_IMAGE_READ = 128
DEFAULT_ACTIVITY_IMAGE_READ = 32

def obj(properties, required=(), **extra):
    return dict(type='object', properties=properties, required=list(required), additionalProperties=False, **extra)


TEXT = {'type': 'string', 'minLength': 1, 'pattern': r'\S'}
INTERACTION = obj({'text':TEXT,'from_frame':TEXT,'through_frame':TEXT,
                   'representative_frame_ids':{'type':'array','items':TEXT,'uniqueItems':True,'maxItems':3,
                       'description':'Up to three semantically informative observed originals within this interaction. Replaces the selection when updating the same interaction; [] means no representative image. Originals are already archived by harness.'},
                   'ongoing':{'type':'boolean','description':'False when the interaction is already complete. Otherwise the last interaction reaching the latest frame continues until changed/ended.'}},['text','from_frame','through_frame'])
ENTITY = obj({'name':TEXT,'frame_id':TEXT},['name','frame_id'])
RECORD = obj({
    'place': {'anyOf': [TEXT, {'type': 'null'}], 'description': 'Current observed location. Null when the location is genuinely unknown; omit to retain it.'},
    'activity': {**TEXT, 'description': 'What I am doing now, at the level of a meaningful everyday activity. Omit if unchanged.'},
    'interactions': {'type': 'array', 'maxItems': 8, 'items': INTERACTION,
                     'description': 'Observed interactions, or extend an existing one using the same from_frame. [] explicitly ends the active interaction; omit to continue it. If the last item reaches the latest reviewed frame, it remains active and harness extends its interval on unchanged later rounds. Earlier observed start frames are allowed. All times/IDs are harness-owned.'},
    'entities': {'type': 'array', 'maxItems': 12, 'uniqueItems': True, 'items': ENTITY,
                 'description': 'Important entity and one actually observed evidence frame. No image data or box; harness already archives every original.'},
    'refine_activity': {'type': 'boolean', 'const': True,
                        'description': 'Correct the description of the SAME ongoing activity, preserving its ID. Real changes use an ordinary activity update.'},
    'end_activity': {'type': 'boolean', 'const': True,
                     'description': 'Observed activity ended without an immediate replacement. Never use to complete a user task.'},
}, minProperties=1, dependentRequired={'refine_activity': ['activity']})


def arguments(id_schema):
    timestamp = {**TEXT, 'pattern': r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$'}
    duration = {**TEXT, 'pattern': r'^P(?=\d|T\d)(?:\d+D)?(?:T(?=\d)(?:\d+H)?(?:\d+M)?(?:\d+(?:\.\d+)?S)?)?$'}
    time_filter = {'oneOf': [
        obj({'absolute': obj({'start': timestamp, 'end': timestamp}, ['start', 'end'])}, ['absolute']),
        obj({'relative': obj({'start_ago': duration, 'end_ago': duration}, ['start_ago', 'end_ago'])}, ['relative'])],
        'description': 'Exact time lookup, never vector scoring. Absolute: ISO 8601 timestamps with timezone. Relative: ISO 8601 durations before the CURRENT observation time, oldest first; PT5M/PT5M means five minutes ago, PT5M/PT0S means the last five minutes. Equal endpoints query an instant.'}
    common = {'time': time_filter}
    level = {'enum': ['activity', 'interaction', 'entity', 'place']}
    search = obj({'place': {**TEXT, 'description':'Desired place; compared only with stored place text.'},
                  'activity': {**TEXT, 'description':'Desired activity; compared only with stored activity text.'},
                  'interaction': {**TEXT, 'description':'Search individual interactions; return selected matches grouped under their activities, without unrelated children.'},
                  'entity': {**TEXT, 'description':'Search individual entities; return selected matches grouped under their activities, without unrelated children.'},
                  'order': {'enum': ['relevance', 'earliest', 'latest']},
                  'limit': {'type': 'integer', 'minimum': 1, 'maximum': 32,
                            'description':'Default 8. With interaction/entity conditions, limit child hits before grouping by activity; otherwise limit complete activity entries.'},
                  **common},
                 anyOf=[{'required': [k]} for k in ['place', 'activity', 'interaction', 'entity', 'time']])
    browse = obj({'node_id': id_schema, 'level': level,
                  'offset': {'type': 'integer', 'minimum': 0},
                  'limit': {'type': 'integer', 'minimum': 1, 'maximum': 32}, **common},
                 **{'not': {'required': ['node_id', 'level']}})
    inspect={'oneOf':[
        obj({'interaction_id':id_schema,
             'limit':{'type':'integer','minimum':1,'maximum':MAX_IMAGE_READ,
                      'description':'When supplied, inspect this many unseen context frames near the interaction representatives. Omit limit and time to show representatives only.'},
             **common},['interaction_id']),
        obj({'entity_id':id_schema,'frame_id':{**TEXT,'description':'Optional known reference image of this entity. Omit for its latest cited view.'}},['entity_id']),
        obj({'activity_id':id_schema,
             'limit':{'type':'integer','minimum':1,'maximum':MAX_IMAGE_READ,'default':DEFAULT_ACTIVITY_IMAGE_READ,
                      'description':'Uniformly sample unseen originals belonging to this activity; repeat to see additional frames.'},
             **common},['activity_id'])]}
    expand=obj({'interaction_id':id_schema,
                'limit':{'type':'integer','minimum':1,'maximum':MAX_IMAGE_READ,'default':8,
                         'description':'Additional frames to sample uniformly within the interaction, excluding originals already visible in context.'},
                **common},['interaction_id'])
    # The old backend adapter still validates its input; it is not a model tool.
    return {'memory_record': copy.deepcopy(RECORD), 'memory_retrieve': search, 'memory_browse': browse,
            'memory_inspect':inspect,'memory_expand':expand}


PROMPT = """Memory is a simple journal: WHERE I am and WHAT meaningful activity I am doing.
Each activity keeps its important interactions and key entities. No phase/action hierarchy.
Every output includes memory: [] when nothing important changed, otherwise at most ONE patch:
{"memory":[{"place":"bathroom","activity":"replacing the spring rod in the paper holder",
"interactions":[{"text":"I removed the old brass rod and compared it with the silver replacement.","from_frame":"f10","through_frame":"f17","representative_frame_ids":["f12","f17"],"ongoing":false}],
"entities":[{"name":"old brass rod","frame_id":"f12"},{"name":"silver replacement rod","frame_id":"f17"}]}]}
Interactions additionally select representative_frame_ids: zero to three observed originals inside their span. Update replaces that interaction's selection; omission retains it. All originals are already archived.
Fields are incremental: omit unchanged place/activity; entities add NEW key objects or people.
memory_state shows current place/activity and the active interaction, with its original from_frame.
Omit interactions (including memory:[]) to CONTINUE that interaction: harness extends its end
across new observed frames, preserving its ID. A new interaction closes the old one at its boundary.
Use interactions:[] when the interaction ended without replacement. For an already completed
fact set ongoing:false on that item, so harness will not extend it into later silence.
To refine/extend the SAME
interaction explicitly, keep its original from_frame and give a later through_frame; do not
reset from_frame every round. If the last written interaction reaches the latest reviewed frame
it remains active unless ongoing:false; an earlier through_frame means it already ended. Earlier original frames
observed by this session can anchor continuing interactions. A new activity cannot inherit an
interaction from a previous activity. Read retained history to avoid repeating completed facts. New camera frames,
elapsed time, a head turn, walking a few steps, changing hands and continued behavior do not
require new records. Prefer a few meaningful outcomes over a running visual commentary.
Before the first review initialize activity and place (null if truly unknown). Reassess the
current activity against the new evidence: shopping -> driving, or adjusting a thermostat ->
returning to replace a rod, requires an activity update. A room or 'observing surroundings'
alone is not a useful activity when a concrete ongoing activity is visible. Several substeps
belong to one activity; do not promote looking, grasping or fetching a tool into activities.
Check the actual place as well: it describes the CURRENT environment, not where this session
began. Entering a vehicle or another room requires a place update even if the overall goal continues.
Use refine_activity:true only to improve the label of the SAME continuing activity; do not
erase completed history. Changed activity/place starts a new timeline segment automatically.
All timestamps and allocated IDs belong to the HARNESS. NEVER output numeric start/end/time,
timestamps, image data/URLs, bounding boxes, phase, action or note inside memory. Cite existing
original frame IDs: interactions use from_frame/through_frame (inclusive), entities use frame_id.
Use actual observed originals, including an earlier start of the SAME continuing interaction;
never invent or reference future frames. New activity transitions stay within this review interval.
The harness resolves frame IDs to video times and archives EVERY original camera frame,
including those you do not cite. These references link evidence; they do not request new image
storage or visual embeddings. The first segment starts with the first reviewed frame. A later
transition is anchored by the earliest evidence reference in that patch, or the observation
cutoff when no evidence is cited. The batch range records boundary uncertainty.
Write memory only when memory_update is an interval object; on memory_update:false use [].
Memory commits before speech/task side effects. Do not resubmit an already committed patch
because its asynchronous text index is pending. An ended activity does not end a user task.
Prioritize original frames and exchanges still visible in the current context. Only when the
needed evidence has left this context use memory_retrieve (place/activity/interaction/entity and time),
memory_browse (navigate known IDs), or memory_inspect (activity_id OR interaction_id OR entity_id). Reads expose only
archived windows after a context rotation. Current-window writes are hidden from retrieval.
Place, activity, interaction and entity have separate text embeddings. Time is NOT embedded.
memory_retrieve accepts only named text conditions: place, activity, interaction and entity.
There is NO free-text query or fields selector. Provide one or more conditions, e.g.
{"place":"kitchen","activity":"making tea","entity":"red cup"}. FIRST apply time, if supplied,
to narrow candidates. THEN compare each supplied text condition ONLY with its matching stored
field. Array fields use their best matching item. Add all supplied field scores with equal
weight and rank; omitted conditions contribute nothing. Results include the score breakdown.
The time filter is an exact database interval query; it contributes no similarity score.
Use time:{"absolute":{"start":"2026-01-01T08:00:00+08:00","end":"2026-01-01T09:00:00+08:00"}}
or time:{"relative":{"start_ago":"PT1H","end_ago":"PT30M"}}. Relative durations are before the
CURRENT observation time, even when reading archived windows. PT5M/PT5M asks about five minutes
ago; PT5M/PT0S asks about the last five minutes. Harness calculates the interval. Do not calculate
dates yourself. A time-only lookup needs no text condition or vector call. Querying a time range returns
whole overlapping activity entries when no interaction/entity condition is supplied. With
interaction/entity conditions, return only selected matching children and their parent activity,
grouping hits from the same activity and omitting unqueried/unmatched siblings. limit caps child
hits before grouping (default8); activity/place/time-only queries retain complete entries. No images.
memory_inspect takes exactly one activity_id OR interaction_id OR entity_id, never entry_ids or a bare
frame_ids list. An interaction returns ONLY its model-selected representative_frame_ids
(up to three originals), with its text/time. An entity returns its latest cited original;
optional frame_id selects another known cited view of that same entity. An activity samples
its saved originals even without interactions/entities: optional time and limit (default32,
max128); repeat for unseen frames or narrow time. Parent activity context is already in
memory_retrieve; inspect does not repeat the whole activity.
If the representatives do not answer the question, call memory_inspect with the same
interaction_id and limit=1..128 to inspect additional nearby context frames. Supplying time
also selects context frames (default 8 when limit is omitted). Already-visible originals
are excluded. Optional time uses the SAME absolute or
relative format as retrieve, narrowing the interaction before sampling. Repeat expansion if
needed or narrow the time range for more detail. Originals remain fully archived regardless
of representatives. Only returned_frame_ids or already_visible_frame_ids have images in the
current context; deferred_frame_ids have NOT been shown. Inspect/expand them before cropping.
image_crop may inspect an already visible original; it never writes memory. Treat similarity
as relevance, not proof of identity or a first/last occurrence. The harness real_time field gives
the current capture time and clock source. Benchmarks use a fixed SIMULATED date advanced by
video time, not the recording's actual date. Deployment uses actual capture time.
"""

REPAIR = """This session uses place/activity memory, not a hierarchy. Include memory in every output.
On memory_update:false use []. Otherwise return [] for no important change or one incremental
patch with place, activity, interactions and/or entities. Initialize place and activity once.
Omitted fields retain state. Omitted interactions continue the active interaction, with its end
automatically extended by harness; interactions:[] ends it. A different interaction starts a new
record, not a new record on every frame. An already completed fact uses ongoing:false.
To extend/refine the same record use its original from_frame.
Interactions are {text,from_frame,through_frame,representative_frame_ids}; entities are {name,frame_id}, including people.
Referenced originals must already have been observed; ongoing interactions may start in earlier
rounds. Never write phase/action/note, numeric
timestamps, bounding boxes or image data. Frame IDs are evidence references to automatic
archives, not model-selected storage. All allocated IDs and times are maintained by the harness. A new activity
or place opens a new observed timeline segment; task termination is separate.
memory_retrieve accepts named place/activity/interaction/entity text conditions, NOT query/fields.
Filter by time FIRST, then score each supplied condition against its own stored field, sum
with equal weight and rank. Interaction/entity queries return selected matching children grouped
under their parent activity, without unrelated siblings. limit caps child hits before grouping;
other queries return complete activity entries. No images. Time is never an embedding:
time:{"relative":{"start_ago":"PT5M","end_ago":"PT0S"}} or
time:{"absolute":{"start":"2026-01-01T08:00:00+08:00","end":"2026-01-01T09:00:00+08:00"}}.
Relative durations are anchored to the current observation, not the archive cutoff.
memory_inspect accepts activity_id (optional time and limit, default32/max128),
interaction_id OR entity_id (with optional frame_id for that entity),
not entry_ids or arbitrary frame_ids. memory_inspect(interaction_id,limit,time?) samples more
frames from that interaction, excluding originals already visible. Representative selections
are representative_frame_ids (at most three original IDs inside the interaction span).
These replace the prior selection for the same interaction; empty means no representative. Do not use level or include_images in memory_retrieve.
"""

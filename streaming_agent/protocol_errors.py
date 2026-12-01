"""Actionable JSON Schema diagnostics without dumping/truncating whole objects."""

from __future__ import annotations

import copy

from jsonschema import Draft202012Validator


def _path(parts):
    return ".".join(map(str, parts)) or "output"


def _hint(parts, validator, *, tool_name=None, hierarchy=False):
    path = _path(parts)
    if parts and parts[0] == 'tasks' and (parts[-1] == 'options' or 'options' in parts):
        return 'Use mode=choice with the full question in text and EVERY original labeled option in options, e.g. {"A":"full text","B":"full text"}. Copy options; do not invent or omit them.'
    if parts and parts[0] == 'tasks' and validator == 'not':
        return 'options is valid only with mode=choice. Use choice for an option-based question; other task modes do not carry options.'
    if tool_name == "memory_record":
        if parts and parts[-1] == "start_frame_id":
            return "start_frame_id is the temporal boundary and must identify a visible original. frame_id separately selects image evidence; omit frame_id for a text-only record."
        if path.endswith(".frame_id") and "entities" not in parts:
            location = (
                f"memory[{parts[1]}].frame_id"
                if len(parts) > 1 and parts[0] == "memory"
                else "memory[i].frame_id"
            )
            return f"Put the visible original frame_id at the MEMORY RECORD root, beside activity/phase/action/note ({location}), NEVER inside entities. If no visual evidence is intended, omit bbox_1000 too."
        if parts and parts[-1] in {"activity", "phase", "action"}:
            return "Every memory record needs activity, phase, action and note. Reassess the scene; repeat exact labels only if still valid. Do not use Unclassified/unknown/unchanged placeholders."
        if ".event" in path or ".object" in path:
            return "Use activity/phase/action/note and entities in memory records; flat event/object.view fields are not part of this format."
        if path.endswith(".bbox_1000") and "entities" not in parts:
            return "Put bbox_1000 inside an entities item with name OR id; frame_id stays at the memory record root."
        if "entities" in parts and parts[-1] in {
            "description",
            "entity_id",
            "view",
            "frame_id",
        }:
            return "Each entity uses name OR id and optional bbox_1000. Move frame_id to the MEMORY RECORD root beside activity/phase/action/note, never inside entities."
    if tool_name == "memory_browse" and path.endswith(".include_images"):
        return "memory_browse returns the tree without images. Use returned frame IDs with memory_inspect to view originals."
    if hierarchy and tool_name == "memory_retrieve" and path.endswith(".filters"):
        return "Use node_id, entity_id, time_range or wall_time directly; this hierarchy search has no filters object."
    if path.endswith(".arguments.event_id"):
        return "Put event_id inside arguments.event, alongside event.text."
    if path.endswith(".event.object.frame_id"):
        return "Put frame_id inside event.object.view, alongside bbox_1000."
    if path.endswith(".event.object.view.frame_id"):
        return "Each view needs its original frame_id and bbox_1000 together."
    if path.endswith(".event.text"):
        return "Supply a brief observation in event.text, including for appends and corrections."
    if path.endswith(".event.object") and validator == "required":
        return "state_changes describes an object's state. Add object or put a general activity in event.text/action."
    if path.startswith("continuation.") and validator == "additionalProperties":
        return "Use only goals_and_constraints, progress_and_decisions, next_steps, open_questions, evidence_and_uncertainty."
    if (
        parts
        and parts[-1]
        in {
            "goals_and_constraints",
            "progress_and_decisions",
            "next_steps",
            "open_questions",
            "evidence_and_uncertainty",
        }
        and len(parts) == 1
    ):
        return "Put this field inside continuation. Compaction has only summary and continuation at the top."
    if path.endswith(".arguments.bbox_1000"):
        if tool_name == "image_crop":
            return "Use positive-area integer [x1,y1,x2,y2] in 0..1000 on the visible original; bbox_1000 belongs directly in image_crop.arguments."
        return (
            "For image search put frame_id and bbox_1000 inside arguments.image_query."
        )
    return None


def schema_issues(schema, value, prefix=(), *, tool_name=None, hierarchy=False):
    """Collect independent failures, selecting the actual name/op/entity branch."""
    issues = []

    def emit(parts, code, message, hint=None):
        item = {"path": _path(parts), "code": code, "message": message}
        actual_tool = tool_name
        if actual_tool is None and parts and parts[0] == "memory":
            actual_tool = "memory_record"
        if (
            actual_tool is None
            and isinstance(value, dict)
            and len(parts) >= 2
            and parts[0] == "tools"
            and isinstance(parts[1], int)
        ):
            calls = value.get("tools", [])
            if (
                isinstance(calls, list)
                and parts[1] < len(calls)
                and isinstance(calls[parts[1]], dict)
            ):
                actual_tool = calls[parts[1]].get("name")
        hint = hint or _hint(parts, code, tool_name=actual_tool, hierarchy=hierarchy)
        if hint:
            item["hint"] = hint
        if item not in issues:
            issues.append(item)

    def visit(error, base):
        parts = (*base, *error.absolute_path)
        instance, spec, rule = error.instance, error.schema, error.validator
        if rule in {"oneOf", "anyOf"}:
            branches = spec[rule]
            if isinstance(instance, dict):
                # Resolve the declared tool/task operation, rather than showing
                # errors for five unrelated alternatives.
                for discriminator in ("name", "op"):
                    if not all(
                        discriminator in b.get("properties", {}) for b in branches
                    ):
                        continue
                    allowed = []
                    chosen = None
                    for branch in branches:
                        declaration = branch["properties"][discriminator]
                        values = declaration.get("enum", [declaration.get("const")])
                        allowed.extend(values)
                        if (
                            discriminator in instance
                            and instance[discriminator] in values
                        ):
                            chosen = branch
                    if chosen is not None:
                        inspect(chosen, instance, parts)
                    else:
                        emit(
                            (*parts, discriminator),
                            "enum",
                            "Expected one of: " + ", ".join(map(str, allowed)),
                        )
                    return
                entity_keys = next(
                    (
                        keys
                        for keys in (("entity_id", "description"), ("id", "name"))
                        if all(
                            any(k in b.get("required", []) for k in keys)
                            for b in branches
                        )
                    ),
                    None,
                )
                if entity_keys:
                    reference, label = entity_keys
                    provided = [k for k in entity_keys if k in instance]
                    if len(provided) != 1:
                        emit(
                            parts,
                            "entity_reference_choice",
                            f"Use exactly one of {reference} and {label}.",
                            f"Existing entity: keep {reference} and remove {label}. New entity: keep {label} and omit {reference}.",
                        )
                    key = reference if reference in instance else label
                    selected = next(b for b in branches if key in b.get("required", []))
                    # Still report independent view/text errors in this object.
                    candidate = dict(instance)
                    if len(provided) == 2:
                        candidate.pop(label)
                    if provided:
                        inspect(selected, candidate, parts)
                    return
                required = [b.get("required") for b in branches]
                if all(required):
                    emit(
                        parts,
                        "required_any",
                        "Supply at least one of: "
                        + ", ".join(" + ".join(items) for items in required),
                    )
                    return
                if (
                    {"before", "after"}.issubset(instance)
                    and instance["before"] is None
                    and instance["after"] is None
                ):
                    emit(
                        parts,
                        "empty_state_change",
                        "At least one of before and after must be a nonempty string.",
                    )
                    return
            typed = [b for b in branches if "type" in b]
            matching = [
                b
                for b in typed
                if Draft202012Validator.TYPE_CHECKER.is_type(instance, b["type"])
            ]
            if len(matching) == 1:
                inspect(matching[0], instance, parts)
                return
            types = [b["type"] for b in typed]
            emit(
                parts,
                rule,
                "Expected " + " or ".join(types)
                if types
                else "Value does not match an allowed shape.",
            )
        elif rule == "required":
            for field in error.validator_value:
                if field not in instance:
                    emit((*parts, field), rule, f"Missing required field '{field}'.")
        elif rule == "dependentRequired":
            for field, required in error.validator_value.items():
                if field in instance:
                    for name in required:
                        if name not in instance:
                            emit((*parts, name), rule, f"'{field}' requires '{name}'.")
        elif rule == "additionalProperties" and isinstance(instance, dict):
            for field in sorted(set(instance) - set(spec.get("properties", {}))):
                emit((*parts, field), rule, f"Unexpected field '{field}'.")
        elif rule == "maxItems":
            emit(
                parts,
                rule,
                f"at most {error.validator_value} items, received {len(instance)}",
            )
        elif rule == "minItems":
            emit(parts, rule, f"At least {error.validator_value} items required.")
        elif rule == "type":
            emit(
                parts,
                rule,
                f"Expected {error.validator_value}; received {type(instance).__name__}.",
            )
        elif rule in {"maximum", "minimum", "maxLength", "minLength", "pattern"}:
            emit(parts, rule, f"Must satisfy {rule}={error.validator_value}.")
        elif rule in {"enum", "const"}:
            emit(parts, rule, f"Expected {error.validator_value!r}.")
        elif rule == "uniqueItems":
            emit(parts, rule, "Remove duplicate items.")
        else:
            emit(parts, str(rule), f"Value violates '{rule}'.")

    def inspect(subschema, instance, parts):
        for error in Draft202012Validator(subschema).iter_errors(instance):
            visit(error, parts)

    inspect(schema, value, tuple(prefix))
    return issues


def describe_issues(issues):
    return "\n".join(
        f"{item['path']}: {item['message']}"
        + (" " + item["hint"] if item.get("hint") else "")
        for item in issues
    )


REPAIR_INSTRUCTION = """This transaction was rejected; none of its actions were committed.
Return a complete corrected JSON object, retaining intended work that is still valid.
For a task reply, use this JSON shape with the actual task ID.
{"speech":{"text":"Answer","focus":["T1"]}}
Use active task IDs from repair_state.committed_tasks or tasks you activate earlier in this response.
Drop replies for completed or cancelled tasks. Use an empty focus array for an independent reply.
{"speech":{"text":"Hello","focus":[]}}
Omit speech when there is nothing to say.
Task lifecycle is explicit: terminate finishes work; wait_for_user waits for user input. Do not repeat work that earlier turns
already committed. Speak directly when useful; use tasks for work that should persist.
Rejected additions were not committed: resubmit the still-needed add(task_id,text,mode) with
an unused ID. If answering that new request now, include add, speech and terminate with the
SAME task_id in the SAME output, with add first. For an already committed task use its current
ID instead of adding it again. Every add and terminate requires task_id; do not rely on implicit targeting.
Use repair_state for committed mode/status/pending, queued tools and ready replies.
available_ops lists useful next operations; arguments, task state, event time and
goal satisfaction still apply. Task add/update/cancel/pause/resume may follow your assessment
of observations, progress or user input; a new user message is not required. Never output revisions or source IDs.
If a reply is ready, avoid repeating it; other tasks and new information may still be handled.
Settle that reply's delivery before terminating its task.
An active task may use speech or enabled tools directly. The harness tracks in-flight work
automatically. Continue pending work at its own video_time; use earlier replies to avoid
repeating unchanged information. Follow the session's required mode.
Task operations run in list order; update changes the goal before an accompanying reply.
Tools contain only name/arguments, no call ID, dependencies or outer task_id. Tool arguments
must follow the currently enabled output_schema. Calls may accompany speech and task operations.
Use received results as evidence; if one tool needs another's result, request it in a later
observation. Tool execution is independent of task completion/waiting. Unchanged action lists may be omitted.
"""

HIERARCHY_REPAIR = """This session requires memory in EVERY ordinary output, separate from tools.
Records are allowed ONLY if the original observation contains a memory_update interval object.
memory_update:false explicitly disables writing this turn, overriding earlier update requests.
Otherwise
return memory:[] while still handling speech/tasks/tools. On a requested update, review the
entire from_frame..through_frame interval already visible in history, not just this turn's images.
Every reviewed frame must have a named activity/phase/action path. If there is no active path,
add an initial record covering the beginning before any later transition. If a path continues,
memory:[] extends it across the reviewed frames without adding notes. An incomplete review
commits nothing: use the reported uncovered frame IDs to describe the missing earlier state;
do not move a later event backward to fill a gap. First-frame image attachment is optional.
Write only for initial path setup, actual events/transitions or new useful facts. After the
active path exists, no change or new information means memory:[], EVEN with new_frames>0.
Static images, continued behavior, elapsed time, a new batch and handoff do not require notes.
Every emitted record MUST contain activity, phase, action and note.
Reassess all three levels against the current evidence. A changed action/stage in note requires
updating its hierarchy label; note-only records and Unclassified/unknown/unchanged placeholders
are invalid. Repeated exact labels reuse nodes; do not invent transitions just to vary labels.
On a requested review with no active activity/phase/action, initialize the path once.
Use start_frame_id for the FIRST frame showing each transition. frame_id ONLY selects visual
evidence, never the start. A later evidence image must be inside the declared event. Text memory
can specify start_frame_id without frame_id; neither field invents semantic labels for prior frames.
Changing the activity label automatically closes the previous path. For a transition, write
the NEW activity at its first frame, without end_activity or a separate closing record.
end_activity ends the activity named IN THAT RECORD, not a different previous activity.
If intent is unclear, describe what is visible or the visibility limitation, without inventing a goal.
Without start_frame_id, the first declaration initializes the review interval; subsequent changes
apply at cutoff. No Unclassified nodes are automatically generated. Records use activity/phase/action/note/place/entities,
with optional start_frame_id (boundary) and frame_id (image evidence).
Entities use name OR id. bbox_1000 requires frame_id at the MEMORY RECORD root beside
activity/phase/action/note, NEVER inside entities. No event/object.view fields. Do not call
memory_record or memory_index as tools. Rejected transactions wrote nothing; resubmit valid
records. Already committed records need no repetition while background indexing is pending.
Browse a known node with memory_browse (no include_images); inspect original frame_ids with
memory_inspect, then image_crop(frame_id,bbox_1000) only once the original is visible.
"""

LEGACY_MEMORY_REPAIR = """For enabled legacy keyframe_write, event needs text; event_id belongs
inside event. Use entity_id OR description. object.view contains frame_id/bbox_1000 together.
memory_inspect takes frame_ids; image_crop crops an already visible original.
"""


def repair_feedback(
    error, rejected_output, *, committed_tasks=(), state=None, hierarchy=False, activity_memory=False,
    window_memory=False, memory_requested=False
):
    from .activity_schema import REPAIR as ACTIVITY_REPAIR
    from .window_memory import REPAIR as WINDOW_REPAIR, ORDINARY_REPAIR
    issues = getattr(error, "issues", None) or [
        {"path": "transaction", "code": "semantic", "message": str(error)}
    ]
    return {
        "protocol_error": str(error),
        "protocol_errors": issues,
        "rejected_output": rejected_output,
        "instruction": REPAIR_INSTRUCTION
        + ((WINDOW_REPAIR.format(permission='REQUESTED') if memory_requested else ORDINARY_REPAIR) if window_memory else ACTIVITY_REPAIR if activity_memory else HIERARCHY_REPAIR if hierarchy else LEGACY_MEMORY_REPAIR),
        "repair_state": copy.deepcopy(state)
        if state is not None
        else {
            "committed_tasks": list(committed_tasks),
        },
    }

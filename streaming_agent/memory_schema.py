"""Small optional memory arguments; no changes to the foreground envelope."""

from __future__ import annotations

import copy

MEMORY_TOOLS = frozenset(
    {
        "keyframe_write",
        "memory_retrieve",
        "memory_inspect",
        "memory_index",
        "memory_browse",
    }
)
MEMORY_READ_TOOLS = frozenset({"memory_retrieve", "memory_inspect", "memory_browse"})


def arguments(id_schema, frame_id_schema):
    def obj(props, required=(), **extra):
        return {
            "type": "object",
            "properties": props,
            "required": list(required),
            "additionalProperties": False,
            **extra,
        }

    def text():
        return {"type": "string", "minLength": 1}

    def items(schema, minimum=0, maximum=None, unique=False):
        return {
            "type": "array",
            "items": schema,
            "minItems": minimum,
            **({"maxItems": maximum} if maximum is not None else {}),
            **({"uniqueItems": True} if unique else {}),
        }

    def choices(values, default=None):
        return {
            "type": "string",
            "enum": values,
            **({"default": default} if default is not None else {}),
        }

    ident, frame = copy.deepcopy(id_schema), copy.deepcopy(frame_id_schema)
    box = {
        "type": "array",
        "minItems": 4,
        "maxItems": 4,
        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
        "description": "[x1,y1,x2,y2], normalized 0..1000 on the referenced original frame; positive area required.",
    }
    view = obj(
        {"frame_id": frame, "bbox_1000": box},
        ["frame_id", "bbox_1000"],
        description="Persist the full original and box. ONLY these cropped pixels are embedded for visual retrieval.",
    )
    entity_ref = {
        "description": "Choose exactly one: entity_id reuses a returned entity; description creates a new candidate. Never send both.",
        "oneOf": [
            obj({"entity_id": ident}, ["entity_id"]),
            obj({"description": text()}, ["description"]),
        ],
    }
    object_ref = {
        "description": "Choose entity_id OR description. Optional view must contain its own frame_id and bbox_1000.",
        "oneOf": [
            obj({"entity_id": ident, "view": view}, ["entity_id"]),
            obj({"description": text(), "view": view}, ["description"]),
        ],
    }
    change = obj(
        {
            "attribute": text(),
            "before": {"anyOf": [text(), {"type": "null"}]},
            "after": {"anyOf": [text(), {"type": "null"}]},
        },
        ["attribute", "before", "after"],
        anyOf=[
            {"properties": {"before": {"type": "string"}}},
            {"properties": {"after": {"type": "string"}}},
        ],
    )
    event = obj(
        {
            "text": {
                **text(),
                "description": "Required brief observation for every write, including appends and corrections.",
            },
            "event_id": ident,
            "actor": choices(["wearer", "other", "unknown"], "unknown"),
            "object": object_ref,
            "place": entity_ref,
            "action": text(),
            "state_changes": {
                **items(change, minimum=1),
                "description": "Changes to an associated object's state. A new event must provide object; record general activity in text/action instead.",
            },
            "certainty": choices(["observed", "inferred"], "observed"),
            "closed": {
                "type": "boolean",
                "default": True,
                "description": "New entries default closed; appends inherit. Describes the recorded episode, never task completion.",
            },
            "corrects_entry_id": ident,
        },
        ["text"],
        dependentRequired={"corrects_entry_id": ["event_id"]},
        allOf=[
            {
                "if": {
                    "required": ["state_changes"],
                    "not": {"required": ["event_id"]},
                },
                "then": {"required": ["object"]},
            }
        ],
    )
    time_range = obj(
        {
            "start": {"type": "number", "minimum": 0},
            "end": {"type": "number", "minimum": 0},
        },
        minProperties=1,
    )
    filters = obj(
        {
            "event_id": ident,
            "object_id": ident,
            "place_id": ident,
            "time_range": time_range,
            "relative_to": obj(
                {
                    "event_id": ident,
                    "relation": choices(["before", "after", "overlaps"]),
                },
                ["event_id", "relation"],
            ),
        },
        minProperties=1,
    )
    write = obj(
        {
            "frame_id": frame,
            "related_frame_ids": {
                **items(frame, minimum=1, unique=True),
                "description": "Additional visible original evidence. The object.view.frame_id is included automatically after validation; no need to repeat it here.",
            },
            "event": event,
        },
        ["frame_id"],
    )
    search = obj(
        {
            "query": {**text(), "maxLength": 4000},
            "image_query": view,
            "filters": filters,
            "order": choices(["relevance", "earliest", "latest"], "relevance"),
            "limit": {"type": "integer", "minimum": 1, "maximum": 32, "default": 8},
            "neighbors": {"type": "integer", "minimum": 0, "maximum": 2, "default": 0},
            "include_images": {"type": "boolean", "default": True},
        },
        anyOf=[
            {"required": ["query"]},
            {"required": ["image_query"]},
            {"required": ["filters"]},
        ],
    )
    inspect = obj(
        {"frame_ids": items(frame, minimum=1, maximum=32, unique=True)}, ["frame_ids"]
    )
    crop = obj(
        {"frame_id": frame, "bbox_1000": box},
        ["frame_id", "bbox_1000"],
        description="Crop an original image already visible in this model context. Inspect a stored image first; coordinates are on the full original.",
    )
    return {
        "keyframe_write": write,
        "memory_retrieve": search,
        "memory_inspect": inspect,
        "image_crop": crop,
    }


def memory_ids(value):
    """Collect returned record IDs, including model-chosen activity names."""
    ids = set()
    if isinstance(value, dict):
        if isinstance(value.get('id'), str) and (
            value.get('kind') == 'activity' or isinstance(value.get('activity'), str)
        ):
            ids.add(value['id'])
        for key, item in value.items():
            if key in {
                "entity_id",
                "object_id",
                "place_id",
                "event_id",
                "entry_id",
                "node_id",
                "parent",
                "parent_id",
                "activity_id",
                "phase_id",
                "action_id",
                "observation_id",
                "interaction_id",
                "active_id",
            } and isinstance(item, str):
                ids.add(item)
            elif (
                key == "id"
                and isinstance(item, str)
                and item.startswith(
                    (
                        "activity_",
                        "phase_",
                        "action_",
                        "observation_",
                        "object_",
                        "entity_",
                        "interaction_",
                        "place_",
                    )
                )
            ):
                ids.add(item)
            elif key == 'activity' and isinstance(item, dict) and isinstance(item.get('id'), str):
                ids.add(item['id'])
            elif key in {"entry_ids", "object_ids", "place_ids", "entity_ids", "interaction_ids"} and isinstance(
                item, list
            ):
                ids.update(x for x in item if isinstance(x, str))
            if key not in {"image", "text", "description", "backend"}:
                ids.update(memory_ids(item))
    elif isinstance(value, list):
        for item in value:
            ids.update(memory_ids(item))
    return ids

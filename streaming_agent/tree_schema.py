"""Small intentions for a harness-owned activity/phase/action/evidence tree."""


def arguments(id_schema, frame_schema):
    def obj(props, required=(), **extra):
        return dict(
            type="object",
            properties=props,
            required=list(required),
            additionalProperties=False,
            **extra,
        )

    text = {"type": "string", "minLength": 1}
    box = {
        "type": "array",
        "minItems": 4,
        "maxItems": 4,
        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
    }
    entity = obj(
        {
            "name": text,
            "id": id_schema,
            "bbox_1000": box,
            "new_instance": {"type": "boolean"},
        },
        oneOf=[
            {"required": ["name"], "not": {"required": ["id"]}},
            {"required": ["id"], "not": {"required": ["name"]}},
        ],
    )
    record = obj(
        {
            "frame_id": {
                **frame_schema,
                "description": "Optional visible original used ONLY as visual evidence / bbox source. Does not set an event boundary. Omit for text-only memory.",
            },
            "start_frame_id": {
                **frame_schema,
                "description": "Optional first visible original frame of the event/change, independent of frame_id. Earlier reviewed frames must be covered by the existing active path or another initial record. Attaches no image by itself.",
            },
            "activity": {
                **text,
                "description": "Overall activity, e.g. preparing dinner. Omit to continue the current activity.",
            },
            "phase": {
                **text,
                "description": "Meaningful stage, e.g. ingredient preparation, cooking, plating. A place is not a phase.",
            },
            "action": {
                **text,
                "description": "Observable action, e.g. slicing cucumber. Unchanged action continues across incoming frames.",
            },
            "note": {
                **text,
                "description": "Observed situation or useful detail, with optional frame evidence; not a replay of previous notes.",
            },
            "place": {
                **text,
                "description": "Optional stable place name, e.g. kitchen. Omit if unchanged.",
            },
            "entities": {
                "type": "array",
                "items": entity,
                "minItems": 1,
                "maxItems": 16,
            },
            "new": {
                "enum": ["activity", "phase", "action"],
                "description": "Only for a distinct new occurrence with the SAME label. Ordinary label changes already open a new node.",
            },
            "refine": {
                "enum": ["activity", "phase", "action"],
                "description": "Improve the label of the SAME ongoing node, preserving its ID and children. Supply the named level's label; ordinary transitions do not use refine.",
            },
            "end_activity": {"type": "boolean", "const": True},
        },
        [],
        anyOf=[
            {"required": [k]}
            for k in (
                "activity",
                "phase",
                "action",
                "note",
                "place",
                "entities",
                "end_activity",
            )
        ],
        allOf=[
            {
                "if": {
                    "required": ["entities"],
                    "properties": {
                        "entities": {"contains": {"required": ["bbox_1000"]}}
                    },
                },
                "then": {"required": ["frame_id"]},
            },
        ]
        + [
            {
                "if": {
                    "required": ["refine"],
                    "properties": {"refine": {"const": level}},
                },
                "then": {"required": [level]},
            }
            for level in ("activity", "phase", "action")
        ],
    )
    relative = obj(
        {
            "start": {"type": "number", "minimum": 0},
            "end": {"type": "number", "minimum": 0},
        },
        minProperties=1,
    )
    absolute = {
        "oneOf": [
            obj(
                {
                    "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23},
                },
                ["date"],
            ),
            obj({"start": text, "end": text}, ["start", "end"]),
        ]
    }
    common = {"time_range": relative, "wall_time": absolute}
    search = obj(
        {
            "query": text,
            "image_query": obj(
                {"frame_id": frame_schema, "bbox_1000": box}, ["frame_id", "bbox_1000"]
            ),
            "level": {"enum": ["activity", "phase", "action", "observation", "entity"]},
            "node_id": {
                **id_schema,
                "description": "Restrict search to this node's subtree. For direct navigation use memory_browse. Without query/image_query specify level explicitly.",
            },
            "entity_id": id_schema,
            "order": {"enum": ["relevance", "earliest", "latest"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
            "include_images": {"type": "boolean"},
            **common,
        },
        anyOf=[
            {"required": [k]}
            for k in (
                "query",
                "image_query",
                "node_id",
                "entity_id",
                "time_range",
                "wall_time",
            )
        ],
    )
    browse = obj(
        {
            "node_id": id_schema,
            "level": {
                "enum": ["activity", "phase", "action", "observation", "entity"],
                "description": "Root catalog to list; use node_id instead to navigate a specific node.",
            },
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 32},
            **common,
        },
        **{"not": {"required": ["node_id", "level"]}},
    )
    return {"memory_record": record, "memory_browse": browse, "memory_retrieve": search}

"""Validate optional visual evidence without inventing a frame for text memory."""

import copy


class RecordUpdateError(ValueError):
    """Only record validation failed; independent actions may still be valid."""


def validate_hierarchy_labels(record, index):
    """Require a model-authored path; never fill it from stale state or note text."""
    placeholders = {
        "unknown",
        "unclassified",
        "unspecified",
        "unchanged",
        "same",
        "same as before",
        "same as previous",
        "n/a",
        "none",
        "null",
        "未分类",
        "未知",
        "未指定",
        "同上",
        "不变",
    }
    for level in ("activity", "phase", "action"):
        value = record.get(level)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"memory[{index}].{level} is required. Every memory record needs activity, phase, action and note; "
                "reassess the current evidence and repeat an existing label only if it still fits."
            )
        key = " ".join(value.casefold().split())
        if key in placeholders or key in {
            f"{prefix} {level}" for prefix in ("unclassified", "unknown", "unchanged")
        }:
            raise ValueError(
                f"memory[{index}].{level} must describe the observed activity/stage/action, not '{value}'. "
                "If the intended goal is unclear, describe the visible situation or visibility limitation without inventing a goal."
            )


def bind_recordings(session, value, snapshot, data):
    if getattr(session,'activity_memory',False):
        return bind_activity_recordings(session,value,snapshot,data)
    records = value.get("memory", [])
    if not session.hierarchy:
        if records:
            raise ValueError(
                "Structured memory output requires hierarchical visual memory"
            )
        return []
    if any(c["name"] == "memory_record" for c in value["tools"]):
        raise ValueError(
            "Put observations in the required memory array, not a memory_record tool call"
        )
    if not data.get("memory_update"):
        if records:
            raise ValueError(
                "No memory_update request in this turn: return memory:[] and handle speech/tasks/tools normally"
            )
        return []
    camera = snapshot.get("memory_review_frames", snapshot.get("new_camera_frames", []))
    if camera and not records:
        state = data.get("memory_state") or {}
        initialized = all(
            state.get(level)
            and state[level].get("id")
            and state[level].get("label")
            and state[level]["label"] != "Unclassified " + level
            for level in ("activity", "phase", "action")
        )
        if not initialized:
            raise ValueError(
                "New camera evidence has no active memory path. Initialize activity, phase, action and note once. "
                "After initialization use memory:[] when there is no change or new useful information, even with new frames."
            )
    visible = {f["id"]: f for f in snapshot["frames"]}
    calls = []
    for index, raw in enumerate(records):
        record = copy.deepcopy(raw)
        validate_hierarchy_labels(record, index)
        if not record["note"].strip():
            raise ValueError(
                f"memory[{index}].note must describe the observed scene, not whitespace"
            )
        for field in ("frame_id", "start_frame_id"):
            if field not in record:
                continue
            frame = visible.get(record[field])
            if (
                frame is None
                or frame.get("source_frame_id", frame["id"]) != frame["id"]
            ):
                raise ValueError(
                    f"memory[{index}].{field} needs a visible original frame"
                )
            if frame["video_time"] > snapshot["video_time"]:
                raise ValueError("Memory evidence exceeds the current cutoff")
        if "frame_id" not in record and any(
            "bbox_1000" in e for e in record.get("entities", [])
        ):
            raise ValueError("A memory object box needs an explicit frame_id")
        calls.append(
            {
                "name": "memory_index",
                "arguments": record,
                "_memory_record": index,
                "task_id": None,
                "depends_on": [],
            }
        )
    return calls


def bind_activity_recordings(session,value,snapshot,data):
    records=value.get('memory',[])
    if getattr(session, 'window_memory', False):
        if not data.get('memory_update'):
            return []
        return [{'name':'memory_index','arguments':{'records':copy.deepcopy(records)},
                 '_memory_window':True,'task_id':None,'depends_on':[]}]
    if len(records)>1:raise ValueError('Use at most one current activity patch per round')
    if records and not data.get('memory_update'):raise ValueError('No memory_update request: use memory:[]')
    state=data.get('memory_state') or {}
    if data.get('memory_update') and snapshot.get('new_camera_frames') and not records and not state.get('activity'):
        raise ValueError('Initialize the current place and activity. All times/images are harness-owned.')
    return [{'name':'memory_index','arguments':copy.deepcopy(record),'_memory_record':index,
             'task_id':None,'depends_on':[]} for index,record in enumerate(records)]

"""Lossless compatibility for unambiguous field placement; never invent facts."""

import copy
import json
import math

TOOLS = {
    "keyframe_write",
    "memory_retrieve",
    "memory_inspect",
    "memory_expand",
    "memory_browse",
    "image_crop",
    "delegate",
    "profile_search",
    "read_result",
}
HANDOFF_FIELDS = (
    "goals_and_constraints",
    "progress_and_decisions",
    "next_steps",
    "open_questions",
    "evidence_and_uncertainty",
)


def normalize_foreground(value):
    if not isinstance(value, dict):
        return value, []
    result, changes = copy.deepcopy(value), []
    supplied_root_fields = set(result)

    def move(source, key, target, target_key, path):
        if key in source and (
            target_key not in target or target[target_key] == source[key]
        ):
            target[target_key] = source.pop(key)
            changes.append({"operation": "move_explicit_field", "path": path})

    for key in ("tasks", "tools", "preferences"):
        if key not in result:
            result[key] = []
            changes.append({"operation": "default_empty_actions", "path": key})
    if "speech" not in result:
        result["speech"] = ""
        changes.append({"operation": "default_empty_speech", "path": "speech"})
    speech = result.get("speech")
    if isinstance(speech, dict):
        for key in ("tasks", "tools", "preferences"):
            if key in speech and (
                key not in supplied_root_fields or result.get(key) == speech[key]
            ):
                result[key] = speech.pop(key)
                changes.append(
                    {"operation": "lift_explicit_action_list", "path": "speech." + key}
                )
        if set(speech) == {"text"} and isinstance(speech["text"], str):
            result["speech"] = speech["text"]
            changes.append({"operation": "unwrap_speech_text", "path": "speech"})
    if not isinstance(result["tools"], list):
        return result, changes
    for index, call in enumerate(result["tools"]):
        if not isinstance(call, dict):
            continue
        path = f"tools.{index}"
        inner = call.get("arguments")
        if (
            set(call) == {"arguments"}
            and isinstance(inner, dict)
            and isinstance(inner.get("name"), str)
            and inner["name"] in TOOLS
        ):
            if "arguments" in inner and set(inner) <= {
                "name",
                "arguments",
            }:
                call = result["tools"][index] = copy.deepcopy(inner)
                changes.append({"operation": "unwrap_complete_tool", "path": path})
            elif "arguments" not in inner:
                for key in ("name",):
                    if key in inner:
                        call[key] = inner.pop(key)
                changes.append(
                    {"operation": "lift_explicit_tool_envelope", "path": path}
                )
        name = call.get("name")
        if not isinstance(name, str) or name not in TOOLS:
            continue
        args = call.get("arguments")
        if not isinstance(args, dict):
            continue
        if (
            name == "memory_retrieve"
            and "image_query" not in args
            and {"frame_id", "bbox_1000"} <= set(args)
        ):
            args["image_query"] = {
                key: args.pop(key) for key in ("frame_id", "bbox_1000")
            }
            changes.append(
                {
                    "operation": "group_explicit_image_query",
                    "path": path + ".arguments.image_query",
                }
            )
        event = args.get("event")
        if name != "keyframe_write" or not isinstance(event, dict):
            continue
        move(args, "event_id", event, "event_id", path + ".arguments.event.event_id")
        move(event, "frame_id", args, "frame_id", path + ".arguments.frame_id")
        obj = event.get("object")
        if isinstance(obj, dict):
            move(obj, "text", event, "text", path + ".arguments.event.text")
            view = obj.get("view")
            if isinstance(view, dict):
                move(
                    obj,
                    "frame_id",
                    view,
                    "frame_id",
                    path + ".arguments.event.object.view.frame_id",
                )
    return (result if changes else value), changes


def normalize_compaction(value):
    # Ordinary replies or missing summary/continuation are still wrong-mode errors.
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("summary"), str)
        or not isinstance(value.get("continuation"), dict)
    ):
        return value, []
    result, changes = copy.deepcopy(value), []
    continuation = result["continuation"]
    for key in HANDOFF_FIELDS:
        if (
            key in result
            and isinstance(result[key], list)
            and (key not in continuation or isinstance(continuation[key], list))
        ):
            current = continuation.setdefault(key, [])
            for item in result.pop(key):
                if item not in current:
                    current.append(item)
            changes.append(
                {"operation": "move_handoff_field", "path": "continuation." + key}
            )
    for container, prefix in ((result, ""), (continuation, "continuation.")):
        allowed = (
            {"summary", "continuation"} if container is result else set(HANDOFF_FIELDS)
        )
        for key in list(container):
            if key in allowed:
                continue
            item = container[key]
            # These counters/timestamps are always computed by PromptHistory.
            if (
                key in {"version", "schema_version", "cutoff", "compacted_turns"}
                and type(item) in (int, float)
                and math.isfinite(item)
            ):
                del container[key]
                changes.append(
                    {
                        "operation": "ignore_model_harness_metadata",
                        "path": prefix + key,
                        "value": item,
                    }
                )
                continue
            target = (
                key[:-5]
                if key.endswith("_note") and key[:-5] in HANDOFF_FIELDS
                else "evidence_and_uncertainty"
            )
            if target in continuation and not isinstance(continuation[target], list):
                continue  # Preserve conflicting types for the model to repair.
            note = (
                item
                if isinstance(item, str) and item.strip() and key == target + "_note"
                else "[" + prefix + key + "] " + json.dumps(item, ensure_ascii=False)
            )
            notes = continuation.setdefault(target, [])
            if note not in notes:
                notes.append(note)
            del container[key]
            changes.append(
                {
                    "operation": "preserve_extra_handoff_note",
                    "path": prefix + key,
                    "destination": "continuation." + target,
                }
            )
    return (result if changes else value), changes

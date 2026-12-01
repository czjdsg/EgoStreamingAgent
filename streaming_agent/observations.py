"""Sparse observations; comparison state is local to each retained history branch."""

from __future__ import annotations

import copy
import json

from .real_time import epoch, iso


def project_observation_time(content, anchor=None):
    """Render a copied model message, preserving numeric time in the stored history."""
    if not content or content[0].get("type") != "text":
        return anchor
    header = content[0]
    try:
        data = json.loads(header["text"])
    except ValueError:
        return anchor
    if not isinstance(data, dict):
        return anchor

    clock = data.pop("real_time", None)
    cutoff = data.get("time")
    if clock and type(cutoff) in (int, float):
        anchor = (epoch(clock["capture_time"]) - cutoff, clock["timezone"])

    def at(seconds):
        if anchor is not None and type(seconds) in (int, float):
            return iso(anchor[0] + seconds, anchor[1])
        return None

    frame_times = {}
    for index, block in enumerate(content):
        if block.get("type") != "image_url":
            continue
        frame_id = block["frame_id"]
        captured_at = block.get("captured_at")
        timestamp = (iso(captured_at, anchor[1]) if captured_at is not None and anchor
                     else at(block["video_time"]))
        frame_times[frame_id] = timestamp
        if index and content[index - 1].get("type") == "text":
            label = content[index - 1]
            if label["text"] == f"Frame {frame_id}, video time {block['video_time']} s":
                label["text"] = f"Frame {frame_id}, time {timestamp}" if timestamp else f"Frame {frame_id}"

    def project(value):
        if isinstance(value, list):
            for item in value:
                project(item)
        if not isinstance(value, dict):
            return
        seconds = value.pop("video_time", None)
        bounds = value.get("time")
        if isinstance(bounds, dict) and ("video" in bounds or "source" in bounds):
            video = bounds.get("video") or {}
            bounds = bounds.get("absolute") or {key: at(video.get(key)) for key in ("start", "end")}
            value.pop("time")
            if all(bounds.get(key) is not None for key in ("start", "end")):
                value["time"] = {key: bounds[key] for key in ("start", "end")}
        captured_range = value.pop("absolute_time_range", None)
        time_range = value.pop("time_range", None)
        if "time" not in value:
            if captured_range and anchor:
                value["time"] = {key: iso(stamp, anchor[1]) for key, stamp in
                                 zip(("start", "end"), captured_range)}
            elif isinstance(time_range, list) and len(time_range) == 2:
                start, end = map(at, time_range)
                if start is not None and end is not None:
                    value["time"] = {"start": start, "end": end}
        if seconds is not None and "time" not in value:
            ident = value.get("id")
            stamp = frame_times.get(ident) if isinstance(ident, str) else None
            stamp = stamp or at(seconds)
            if stamp is not None:
                value["time"] = stamp
        for key, child in value.items():
            if key not in {"arguments", "time"}:
                project(child)

    project(data)
    if type(cutoff) in (int, float):
        data["time"] = clock["capture_time"] if clock else at(cutoff)
    sampling = data.get("visual_sampling", {})
    for key in ("latest_camera_time", "last_retained_frame_time"):
        if key in sampling:
            sampling[key] = at(sampling[key])
    header["text"] = json.dumps(data, ensure_ascii=False, sort_keys=True,
                                indent=2 if "\n" in header["text"] else None)
    return anchor


def task_record(task, inputs, cutoff=None):
    if task["status"] in {"completed", "cancelled"}:
        return {"id": task["id"], "status": task["status"]}
    result = {k: copy.deepcopy(task[k]) for k in ("id", "text", "mode", "status")}
    if task["mode"] == "choice":
        result["options"] = copy.deepcopy(task["options"])
    result["pending"] = (
        [{"video_time": task["pending"]["video_time"]}] if task["pending"] else []
    )
    notes = [
        (n["video_time"], i, n["text"])
        for i, n in enumerate(task.get("work_notes", []))
        if n["revision"] == task["revision"]
        and (cutoff is None or n["video_time"] <= cutoff)
    ]
    if notes:
        result["note"] = max(notes)[2]
    elif task.get("work_notes"):
        result["note"] = None
    return result


def result_metadata(result):
    """Keep retrieval provenance even when image bytes are already in history."""
    value = {
        k: copy.deepcopy(v) for k, v in result.items() if k not in {"frames", "backend"}
    }
    if "frames" in result:
        value["frames"] = [
            {
                k: copy.deepcopy(frame[k])
                for k in (
                    "id",
                    "video_time",
                    "score",
                    "source_frame_id",
                    "bbox_1000",
                    "bbox_pixels",
                )
                if k in frame
            }
            for frame in result["frames"]
        ]
    return value


_RECEIPT_DIAGNOSTICS = {
    'archive_cutoff', 'observation_cutoff', 'cutoff', 'visibility', 'time_owner',
    'model_image_writes', 'visual_index_source', 'score_rule', 'array_field_rule',
    'images_attached', 'fields', 'frame_count', 'reference_frame_count',
    'child_count', 'already_visible_count', 'bbox_pixels',
}
_RECORD_READS = {'memory_retrieve', 'memory_browse', 'memory_inspect'}


def model_result(kind, result):
    """Expose evidence and actionable read state, leaving raw jobs/logs untouched."""
    value = result_metadata(result)
    if kind not in _RECORD_READS | {'image_crop'}:
        return value

    def concise(item):
        if isinstance(item, list):
            return [concise(child) for child in item]
        if not isinstance(item, dict):
            return item
        row = {key: concise(child) for key, child in item.items()
               if key not in _RECEIPT_DIAGNOSTICS}
        if 'activity' in row and 'interactions' in row and 'entities' in row:
            # Complete entries already contain these same IDs in their children.
            row.pop('children', None)
            row.pop('entity_ids', None)
        if row.get('parent') == row.get('entry_id'):
            row.pop('entry_id', None)
        return row

    return concise(value)


def model_error_details(details):
    """Keep repair instructions tied to this call, without duplicate boilerplate."""
    return {key: copy.deepcopy(details[key]) for key in (
        'code', 'issues', 'speech_deferred', 'task_termination_deferred'
    ) if key in details}


def job_record(job, preview_chars):
    result = {k: copy.deepcopy(job[k]) for k in ("id", "kind", "status", "video_time")}
    if job["kind"] == "answer":
        result["task_ids"] = list(job["task_revisions"])
    else:
        result["arguments"] = copy.deepcopy(job["arguments"])
        if job["kind"] == "delegate":
            result["arguments"]["task_id"] = job["task_id"]
    if "error" in job and not (job.get('error_details') or {}).get('issues'):
        result["error"] = job["error"]
    if "error_details" in job:
        result["error_details"] = model_error_details(job["error_details"])
    if "result" in job:
        value = model_result(job['kind'], job["result"])
        if job.get("deferred_image_ids"):
            value["deferred_image_ids"] = list(job["deferred_image_ids"])
        raw = json.dumps(value, ensure_ascii=False)
        # Small results stay structured instead of becoming escaped JSON strings.
        result["result"] = (
            copy.deepcopy(value)
            if job["kind"] in {"read_result", "memory_index", "memory_browse", "memory_inspect"}
            or job["kind"] in {"memory_retrieve","memory_inspect"} and "entries" in value
            or result.get("kind") == "memory_retrieve"
            and "hierarchy" in value
            or len(raw) <= preview_chars
            else {"preview": raw[:preview_chars], "truncated": True, "chars": len(raw)}
        )
    return result


def collect_state(session, data):
    cutoff = data["observation_cutoff"]
    choice_sources = {
        uid
        for task in session.instructions.values()
        if task['mode'] == 'choice' and task['status'] not in {'completed', 'cancelled'}
        for uid in [*task.get('goal_source_input_ids', []), *task.get('source_input_ids', [])]
    }
    jobs, restore_jobs = {}, set()
    for job in session.jobs.values():
        if job.get('memory_window'):
            continue
        if job["video_time"] > cutoff:
            continue
        jobs[job["id"]] = job_record(job, session.config.result_preview_chars)
        task = session.instructions.get(job.get("task_id"))
        pending = task.get("pending") if task else None
        if job["status"] in {"queued", "running", "ready"} or (
            session._current(job) and pending and job.get("event_id") == pending["id"]
        ):
            restore_jobs.add(job["id"])
    audio = None
    if session.transcription:
        audio = {
            "segments": {
                row["segment_id"]: {
                    k: row[k]
                    for k in (
                        "segment_id",
                        "revision",
                        "start_time",
                        "end_time",
                        "text",
                        "is_final",
                    )
                }
                for row in data["audio_evidence"]
            },
            **{
                name: [
                    {
                        k: v
                        for k, v in item.items()
                        if k
                        in {"audio_id", "start_time", "end_time", "status", "error"}
                    }
                    for item in data["audio_input"][name]
                ]
                for name in ("pending", "failed")
            },
        }
    return {
        "tasks": {
            tid: task_record(t, session.inputs, cutoff)
            for tid, t in session.instructions.items()
        },
        "task_sources": {
            tid: task.get("goal_source_text", task["source_text"])
            for tid, task in session.instructions.items()
        },
        "jobs": jobs,
        "restore_jobs": restore_jobs,
        "audio": audio,
        "memory": {
            row["key"]: {k: row[k] for k in ("key", "value", "category")}
            for row in session.profiles.entries()
        },
        "memory_index": [row["key"] for row in session.profiles.index()["entries"]],
        "cutoff": cutoff,
        "memory_state": copy.deepcopy(data.get("memory_state")),
        "activities": copy.deepcopy(data.get("activities")),
        "memory_tree": copy.deepcopy(data.get("memory_tree")),
        "recent_dialogue": [
            copy.deepcopy(row)
            for row in session.dialogue
            if row["video_time"] <= cutoff
            and not (row['role'] == 'user' and row.get('id') in choice_sources)
        ][-6:],
    }


def changed_fields(row, previous, key="id"):
    """Rows are patches by ID; explicit null/[] clears a previously supplied value."""
    change = {
        k: copy.deepcopy(v)
        for k, v in row.items()
        if k != key and (k not in previous or previous[k] != v)
    }
    return {key: row[key], **change} if change else None


def observation_delta(data, state, history, *, window_memory=False):
    previous = history.known_state()
    restoring = bool(history.checkpoint and not history.turns)
    result = {
        "time": data["observation_cutoff"],
        "tasks": copy.deepcopy(list(state["tasks"].values())),
    }
    if data["focus_task_id"]:
        result["focus"] = data["focus_task_id"]
    if data.get("real_time"):
        result["real_time"] = copy.deepcopy(data["real_time"])
    if data.get('visual_sampling'):
        result['visual_sampling'] = copy.deepcopy(data['visual_sampling'])
    users = [
        {k: u[k] for k in ("id", "text", "video_time")}
        for u in data["user_inputs"]
        if not u["processed"]
    ]
    if users:
        result["user"] = users
    if restoring:
        result["resume"] = True
        for row in result["tasks"]:
            source = state["task_sources"].get(row["id"])
            if (
                row.get("status") not in {"completed", "cancelled"}
                and row.get("mode") != "choice"
                and source
                and source != row.get("text")
            ):
                # The original request may contain constraints omitted by the
                # model's task label. Restore it once when its history is gone.
                row["source_text"] = source
        if (
            not window_memory
            and history.checkpoint.get("mode") == "structured_handoff"
            and state["recent_dialogue"]
        ):
            result["recent_dialogue"] = copy.deepcopy(state["recent_dialogue"])
    jobs = []
    for jid, row in state["jobs"].items():
        if window_memory and restoring and jid in history.consumed_results:
            continue
        old = previous.get("jobs", {}).get(jid, {})
        restore = restoring and jid in state["restore_jobs"]
        change = changed_fields(row, old)
        if restoring and (restore or change):
            # Its original declaration is gone, so a resumed result must include
            # its tool/task identity too, even if only its status changed now.
            change = copy.deepcopy(row)
        if change:
            # Reply text already exists in the assistant message. Restore it only
            # for an undelivered reply whose original message was compacted away.
            if row["kind"] == "answer" and not (restore and row["status"] == "ready"):
                change.pop("result", None)
            if len(change) > 1:
                jobs.append(change)
    if jobs or restoring:
        result["jobs"] = jobs
    if "memory_update" in data:
        result["memory_update"] = copy.deepcopy(data["memory_update"])
    if 'memory_state' in data:
        # The activity protocol explicitly supplies the current state on every turn.
        result["memory_state"] = copy.deepcopy(state["memory_state"])
    if 'activities' in data:
        result['activities'] = copy.deepcopy(state['activities'])
    tree = state.get("memory_tree")
    if restoring and tree is not None:
        result["memory_tree"] = {
            name: copy.deepcopy(tree[name])
            for name in (
                "activities",
                "entities",
                "activity_count",
                "entity_count",
                "places",
                "place_count",
                "truncated",
            )
            if name in tree
        }
    if state["audio"] is not None:
        old = {} if restoring else previous.get("audio") or {}
        current = state["audio"]
        audio = {}
        segments = [
            row
            for sid, row in current["segments"].items()
            if old.get("segments", {}).get(sid) != row
        ]
        if segments:
            audio["segments"] = copy.deepcopy(segments)
        for name in ("pending", "failed"):
            if current[name] != old.get(name, []):
                audio[name] = copy.deepcopy(current[name])
        if audio:
            result["audio"] = audio
    old_memory = previous.get("memory", {})
    if not history.turns and (not restoring or not window_memory):
        memory = [copy.deepcopy(state["memory"][key]) for key in state["memory_index"]]
    else:
        memory = [
            copy.deepcopy(row)
            for key, row in state["memory"].items()
            if old_memory.get(key) != row
        ]
        memory += [
            {"key": key, "value": None}
            for key in old_memory
            if key not in state["memory"]
        ]
    if memory:
        result["profiles" if window_memory else "memory"] = memory
    return result


def remember_actions(state, output, session):
    """Record the effects of accepted assistant actions in the retained history.

    Never copy unrelated live state here: tools/ASR may finish during inference,
    and those unseen changes must still be supplied in the next observation.
    """
    known = copy.deepcopy(state)
    for op in output["tasks"]:
        tid = op["task_id"]
        record = task_record(
            session.instructions[tid], session.inputs, state.get("cutoff")
        )
        known["tasks"][tid] = record
    # Tool IDs were allocated by the harness after inference. The model has not
    # seen them yet, so the next jobs delta must acknowledge each new invocation
    # with its identity. Keep raw assistant JSON unchanged for prefix reuse.
    entries = {row["key"]: row for row in session.profiles.entries()}
    for op in output["preferences"]:
        key = op["key"]
        if op["op"] == "forget":
            known["memory"].pop(key, None)
        else:
            known["memory"][key] = {
                k: entries[key][k] for k in ("key", "value", "category")
            }
    return known

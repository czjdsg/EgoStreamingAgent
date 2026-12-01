"""Scripted-model reader: reconstruct context from messages, never Session state.

The existing behavioral fixtures use a materialized view. Wire-level tests inspect
the sparse messages directly instead of using this adapter.
"""

import copy
import json
import re


def read_context(messages):
    tasks, jobs, users, segments, memory = {}, {}, {}, {}, {}
    audio = {"pending": [], "failed": []}
    settings, frames, latest = {}, [], None
    for message in messages:
        content = message["content"]
        if message["role"] == "system":
            marker = "Session settings: "
            if marker in content:
                settings = json.loads(content.rsplit(marker, 1)[1])
            elif 'Normal output_schema:' in content:
                # HTTP fixtures must use the capabilities actually shown to the
                # model; raw session configuration is no longer sent to it.
                text = content.split('Normal output_schema:', 1)[1].lstrip()
                schema, _ = json.JSONDecoder().raw_decode(text)
                props = schema['properties']
                settings = {'enabled_tools': [b['properties']['name']['const']
                    for b in props.get('tools', {}).get('items', {}).get('oneOf', [])],
                    'features': {'profile_memory': 'preferences' in props}}
            continue
        if message["role"] == "assistant":
            value = json.loads(content)
            if not latest or "speech" not in value:
                continue
            for op in value.get("tasks", []):
                action = op["op"]
                if action == "add":
                    tid=op.get('task_id')
                    if tid:
                        mode=op['mode'];question=mode in {'question','choice'}
                        fresh=[u for u in users.values() if not u.get('processed')]
                        at=fresh[-1]['video_time'] if fresh else latest['time']
                        tasks[tid]={'id':tid,'text':op['text'],'mode':mode,'status':'active',
                                    'pending':[{'video_time':at}] if question else []}
                        if not question:tasks[tid]['armed']=True
                        if mode=='choice':tasks[tid]['options']=copy.deepcopy(op['options'])
                    continue  # Older snapshots without IDs still use their receipt.
                tid = op.get("task_id") or latest.get("focus")
                if not tid:
                    active = [
                        k for k, t in tasks.items() if t.get("status") == "active"
                    ]
                    tid = active[0] if len(active) == 1 else None
                if tid not in tasks:
                    continue
                task = tasks[tid]
                if action == "update":
                    task.update(
                        text=op["text"],
                        mode=op["mode"],
                        status="active",
                        armed=True,
                        pending=[],
                    )
                elif action in {"cancel", "pause", "resume"}:
                    task.update(
                        status={
                            "cancel": "cancelled",
                            "pause": "paused",
                            "resume": "active",
                        }[action],
                        pending=[],
                    )
                elif action == "trigger":
                    task.update(armed=False, pending=[{"video_time": latest["time"]}])
                elif action == "rearm":
                    task["armed"] = True
            for op in value.get("preferences", []):
                if op["op"] == "forget":
                    memory.pop(op["key"], None)
                else:
                    memory[op["key"]] = {k: op[k] for k in ("key", "value", "category")}
            for user in users.values():
                user["processed"] = True
            continue
        if not isinstance(content, list):
            continue
        try:
            data = json.loads(content[0]["text"])
        except (KeyError, ValueError, IndexError):
            continue
        if "time" not in data:
            continue
        latest = data
        if data.get("resume"):
            tasks, jobs, users, segments, memory = {}, {}, {}, {}, {}
            audio = {"pending": [], "failed": []}
        for row in data.get("tasks", []):
            task = tasks.setdefault(row["id"], {})
            task.update(copy.deepcopy(row))
            if "source_input_id" in task:
                users.setdefault(
                    task["source_input_id"],
                    {
                        "id": task["source_input_id"],
                        "text": task["source_text"],
                        "video_time": data["time"],
                        "processed": True,
                    },
                )
        for row in data.get("jobs", []):
            job = jobs.setdefault(row["id"], {})
            job.update(copy.deepcopy(row))
            if "result" in job:
                job["result_preview"] = json.dumps(job["result"], ensure_ascii=False)
        for row in data.get("user", []):
            users[row["id"]] = {**row, "processed": False}
        for row in data.get("audio", {}).get("segments", []):
            segments[row["segment_id"]] = row
        for key in ("pending", "failed"):
            if key in data.get("audio", {}):
                audio[key] = data["audio"][key]
        for row in data.get("profiles", data.get("memory", [])):
            if row.get("value") is None:
                memory.pop(row["key"], None)
            else:
                memory[row["key"]] = row
        for block in content:
            if block["type"] == "text":
                match = re.match(r"Frame (.*), video time .* s$", block["text"])
                if match:
                    frames.append(match[1])
    if latest is None:
        raise AssertionError("Missing incremental observation")
    has_result = any(
        row.get("status") in {"completed", "failed"}
        and jobs[row["id"]].get("kind") not in {"answer", "keyframe_write"}
        for row in latest.get("jobs", [])
    )
    event = "user" if latest.get("user") else "tool_result" if has_result else "frame"
    return {
        "event": event,
        "observation_cutoff": latest["time"],
        "focus_task_id": latest.get("focus"),
        "tasks": [
            t
            for t in tasks.values()
            if t.get("status") not in {"completed", "cancelled"}
        ],
        "terminal_tasks": [
            t for t in tasks.values() if t.get("status") in {"completed", "cancelled"}
        ],
        "user_inputs": list(users.values()),
        "jobs": list(jobs.values()),
        "audio_evidence": list(segments.values()),
        "audio_input": audio,
        "available_frame_ids": frames,
        **{
            k: copy.deepcopy(latest[k])
            for k in ("memory_update", "memory_state", "review_range", "recorded_activity",
                      "new_frames", "end_of_stream")
            if k in latest
        },
        "profile_memory": {
            "enabled": settings.get("features", {}).get("profile_memory", False),
            "entries": list(memory.values()),
        },
        **settings,
    }

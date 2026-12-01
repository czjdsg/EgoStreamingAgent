"""The durable Markdown profile and the subset loaded into foreground prompts."""

import base64
from hashlib import sha256
import html
import json
from pathlib import Path
import re


STATE_PREFIX = "<!-- streaming-agent-profile-v1 "
IMAGE_SUFFIX = {
    "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png",
    "image/webp": ".webp", "image/gif": ".gif",
}
STARTUP_TASK_MODES = ("guidance", "watch_once", "watch_repeat", "watch_until_cancel")


def profile_path(directory, profile_id):
    # The existing SQLite profile store can host several users.
    scope = sha256(profile_id.encode()).hexdigest()[:32]
    return Path(directory) / "consolidated" / scope / "profile.md"


def read_profile(path, profile_id):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {"profile_id": profile_id, "days": {}, "entries": {}, "frames": {}}
    if not lines or not lines[-1].startswith(STATE_PREFIX) or not lines[-1].endswith(" -->"):
        raise ValueError("The profile is missing its publication state")
    state = json.loads(base64.b64decode(lines[-1][len(STATE_PREFIX):-4], validate=True))
    if state.get("profile_id") != profile_id:
        raise ValueError("The profile belongs to a different user")
    if any(not isinstance(state.get(field), dict) for field in ("days", "entries", "frames")):
        raise ValueError("Invalid profile publication state")
    return state


def frame_name(frame):
    digest = frame["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid frame digest")
    return digest + IMAGE_SUFFIX[frame["mime_type"]]


def escape_markdown(text):
    text = html.escape(" ".join(text.split()), quote=False)
    return re.sub(r"([\\`*_[\]])", r"\\\1", text)


def render_profile(state):
    lines = ["# 用户画像", ""]
    if state["days"]:
        lines.extend([f'最近已处理日期 {max(state["days"])}', ""])
    for kind, title in (("preference", "用户偏好"), ("routine", "行为规律")):
        lines.extend([f"## {title}", ""])
        entries = sorted(state["entries"].values(), key=lambda entry: (not entry["important"], entry["key"]))
        for entry in entries:
            if entry["kind"] != kind:
                continue
            marker = "**重要** " if entry["important"] else ""
            lines.append(f'- {marker}{escape_markdown(entry["text"])}')
            references = []
            for ident in entry["evidence_ids"]:
                frame = state["frames"][ident]
                when = frame["time"] or f'{frame["day"]} · {frame["video_time"]:g}s'
                label = escape_markdown(f'{when} · {frame["session_id"]}/{frame["frame_id"]}')
                references.append(f"[{label}](evidence/{frame_name(frame)})")
            lines.append("  - 依据 " + "、".join(references))
        lines.append("")
    if tasks := startup_tasks(state):
        lines.extend(["## 会话启动任务", "", "```json",
                      json.dumps({"tasks": tasks}, ensure_ascii=False, indent=2), "```", ""])
    # One atomic file publishes both the readable profile and the cleanup receipt.
    state_text = json.dumps(state, ensure_ascii=False, sort_keys=True).encode()
    lines.append(STATE_PREFIX + base64.b64encode(state_text).decode() + " -->")
    return "\n".join(lines) + "\n"


def foreground_profile(state, *, limit=12, max_chars=2200):
    selected, length = [], 0
    entries = sorted(state["entries"].values(), key=lambda entry: entry["updated_day"], reverse=True)
    for entry in entries:
        if not entry["important"]:
            continue
        row = {"kind": entry["kind"], "text": entry["text"]}
        size = len(json.dumps(row, ensure_ascii=False))
        if len(selected) >= limit:
            break
        if length + size > max_chars:
            continue
        selected.append(row)
        length += size
    return selected


def startup_tasks(state):
    return [entry["startup_task"] for entry in state["entries"].values() if entry.get("startup_task")]


def validate_startup_tasks(tasks, capacity):
    from .agent_protocol import TASK_OP
    from .protocol_errors import describe_issues, schema_issues

    if len(tasks) > capacity:
        raise ValueError("Profile startup tasks exceed the session's active task capacity")
    ids = set()
    for task in tasks:
        if issues := schema_issues(TASK_OP["oneOf"][0], task):
            raise ValueError(describe_issues(issues))
        if task["task_id"] in ids or task["mode"] not in STARTUP_TASK_MODES:
            raise ValueError("Profile startup tasks require unique IDs and standing task modes")
        ids.add(task["task_id"])

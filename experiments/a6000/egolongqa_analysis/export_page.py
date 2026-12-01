"""Add actual window requests, commits, resumes, and camera thumbnails."""

import base64
import gzip
from io import BytesIO
import json
import re
import sys

from PIL import Image, ImageOps
from replay_core import FRAME, collect


EVENT = re.compile(rb'"event": "([^"]+)"')
SHA256 = re.compile(r"[0-9a-f]{64}")
EVENTS = {
    "frame_observed", "memory_request", "memory_usage", "memory_raw", "memory_protocol_error",
    "memory_turn_committed", "memory_window_failed", "context_rotated", "foreground_request",
}


def observation(event):
    for message in reversed(event["messages"]):
        content = message.get("content")
        if message["role"] != "user" or not isinstance(content, list):
            continue
        blocks = [part["text"] for part in content if part["type"] == "text"]
        if not blocks:
            continue
        try:
            envelope = json.loads(blocks[0])
        except ValueError:
            continue
        if not isinstance(envelope, dict):
            continue
        ids = [match[1] for text in blocks[1:] if (match := FRAME.fullmatch(text))]
        if not ids:
            ids = [part["frame_id"] for part in content
                   if part["type"] == "image_url" and part.get("frame_id")]
        return envelope, ids
    return {}, []


def sample(ids, count=3):
    if len(ids) <= count:
        return ids
    return [ids[round(i * (len(ids) - 1) / (count - 1))] for i in range(count)]


def thumb(directory, frame, media):
    asset = frame["image"]
    if not isinstance(asset, dict):
        return None
    digest = asset.get("sha256", "")
    if not SHA256.fullmatch(digest) or asset.get("asset") != "assets/" + digest:
        return None
    if digest not in media:
        source = directory / "trace" / "assets" / digest
        if not source.is_file():
            return None
        with Image.open(source) as image:
            preview = ImageOps.exif_transpose(image).convert("RGB")
            preview.thumbnail((288, 204), Image.Resampling.LANCZOS)
            out = BytesIO()
            preview.save(out, "JPEG", quality=72, optimize=True)
        media[digest] = base64.b64encode(out.getvalue()).decode("ascii")
    return digest


def enrich(case, directory, media):
    windows = {}
    frames = {}
    pending_resume = None
    with (directory / "trace/events.jsonl").open("rb") as stream:
        for line in stream:
            kind = EVENT.search(line[:155])
            if not kind or (name := kind[1].decode()) not in EVENTS:
                continue
            if name == "foreground_request" and pending_resume is None:
                continue
            event = json.loads(line)
            turn = event.get("turn_id")
            if name == "frame_observed":
                frame = event["frame"]
                frames[frame["id"]] = frame
                continue
            if name == "foreground_request":
                content, ids = observation(event)
                if content:
                    pending_resume["resumed"] = {"turn": turn, "t": content.get("time"), "frames": ids,
                                                 "input": content}
                    pending_resume = None
                continue
            if name == "memory_request":
                content, _ = observation(event)
                item = windows.setdefault(turn, {
                    "turn": turn, "t": event["video_time"], "seq": event["seq"], "status": "incomplete",
                    "frames": event["reviewed_frame_ids"], "attempts": [], "start": event["monotonic"],
                })
                item["attempts"].append({"number": event["attempt"], "input": content})
                continue
            if turn not in windows:
                continue
            item = windows[turn]
            attempt = item["attempts"][-1]
            if name == "memory_usage":
                usage = event["usage"]
                attempt["tokens"] = usage.get("prompt_tokens")
                attempt["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            elif name == "memory_raw":
                attempt["output"] = event.get("response")
                attempt["elapsed_ms"] = event.get("elapsed_ms")
            elif name == "memory_protocol_error":
                attempt["error"] = event.get("errors") or event.get("error")
            elif name == "memory_turn_committed":
                receipt = event.get("records") or {}
                if receipt.get("storage_committed"):
                    item.update(status="committed", seq=event["seq"], end=event["monotonic"],
                                receipt={k: receipt[k] for k in ("records", "active_activity_id") if k in receipt})
            elif name == "memory_window_failed":
                item.update(status="failed", seq=event["seq"], end=event["monotonic"])
            elif name == "context_rotated":
                item["rotation"] = {k: event[k] for k in
                                    ("before_frames", "after_frames", "memory_published_through", "semantic_coverage")
                                    if k in event}
                pending_resume = item

    needed = set()
    lookup = {frame["video_time"]: frame_id for frame_id, frame in frames.items()}
    for window in windows.values():
        reviewed = window["frames"]
        window["range"] = [frames[frame_id]["video_time"] if frame_id in frames else None
                           for frame_id in (reviewed[0], reviewed[-1])] if reviewed else None
        preview = sample(reviewed)
        window["samples"] = preview
        needed.update(preview)
        resumed = window.get("resumed")
        if resumed:
            resumed["samples"] = sample(resumed["frames"])
            needed.update(resumed["samples"])
        if window["status"] == "committed":
            output = window["attempts"][-1].get("output") or {}
            for record in output.get("records", []):
                if record.get("from_frame"):
                    needed.add(record["from_frame"])
                for evidence in ("interactions", "entities"):
                    rows = record.get(evidence) or []
                    if rows:
                        selected = rows[0].get("representative_frame_ids", []) or [rows[0].get("frame_id")]
                        needed.update(selected[:1])

    for call in case["calls"]:
        input_record = call.get("input")
        if input_record:
            needed.update(frame_id for frame_id, _ in input_record["frames"])
        for entry in call.get("entries", []):
            for field in ("interactions", "entities"):
                for item in entry.get(field, []):
                    frame_ids = [lookup[t] for t in item[1] if t in lookup]
                    item.append(frame_ids)
                    needed.update(frame_ids[:1])
            related = [w for w in windows.values() if w["status"] == "committed" and w["seq"] < call["seq"]
                       and any(r["activity_id"] == entry.get("id") for r in w["receipt"]["records"])]
            if related:
                entry["write"] = related[-1]["turn"]

    case["windows"] = list(windows.values())
    if media is not None:
        case["frames"] = {frame_id: [frames[frame_id]["video_time"], thumb(directory, frames[frame_id], media)]
                          for frame_id in sorted(needed & frames.keys())}
    return frames


def main():
    media = {}
    replay = collect(lambda case, directory: enrich(case, directory, media))
    replay["media"] = media
    data = json.dumps(replay, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    sys.stdout.buffer.write(gzip.compress(data, compresslevel=5, mtime=0))


if __name__ == "__main__":
    main()

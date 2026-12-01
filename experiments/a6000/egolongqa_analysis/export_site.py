"""Export the full model exchanges and point-in-time memory from finished cases."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import sys
from tarfile import TarInfo, open as open_tar

from PIL import Image, ImageOps
from replay_core import FRAME, FULL, collect
from replay_windows import enrich as read_windows, observation

sys.path.insert(0, str(FULL / "harness_snapshot"))
from streaming_agent.activity_memory import ActivityMemory


TILE = [80, 50, 10, 8]
EVENT = re.compile(rb'"event": "([^"]+)"')
IMAGE_ID = re.compile(r"[0-9a-f]{64}")
ABSOLUTE_FRAME = re.compile(r"Frame (\S+)(?:, time \S+)?")
KINDS = {
    "foreground_request", "memory_request", "http_request", "http_response", "http_error",
    "foreground_raw", "foreground_error", "foreground_turn_skipped", "foreground_usage",
    "memory_raw", "memory_usage", "memory_protocol_error", "memory_turn_committed",
    "memory_window_failed", "context_rotated", "model_silent", "job_queued", "worker_request",
    "worker_result", "worker_error", "worker_failed", "worker_skipped", "answer_ready",
    "answer_delivered", "user_input", "instructions_committed", "end_of_stream_completed",
    "session_started", "session_closed",
}


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def add(archive, name, content):
    member = TarInfo(name)
    member.size = len(content)
    member.mode = 0o644
    archive.addfile(member, BytesIO(content))


def snapshot_windows(case, directory):
    db = directory / "evidence/evidence.sqlite"
    if not db.is_file():
        return
    store = ActivityMemory.__new__(ActivityMemory)
    store.db = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    store.db.row_factory = sqlite3.Row
    store.clock = {"zone": "Asia/Shanghai", "source": "simulated"}
    try:
        for window in case["windows"]:
            graph = store._snapshot("sample", window["t"])
            activities = [row for row in graph["nodes"].values() if row["kind"] == "activity"]
            activities.sort(key=lambda row: (row["time_range"][0], row["id"]))
            window["snapshot"] = [store._entry(graph, item) for item in activities]
            window["active_path"] = graph["active_path"]
    finally:
        store.db.close()


def asset_id(image):
    if not isinstance(image, dict):
        return None
    digest = image.get("sha256", "")
    return digest if IMAGE_ID.fullmatch(digest) and image.get("asset") == "assets/" + digest else None


def wire_messages(messages, bank, interned, frames, by_asset):
    saved = []
    for message in messages:
        parts = message.get("content")
        if isinstance(parts, list):
            content = []
            labeled = None
            for part in parts:
                kind = part.get("type")
                if kind == "text":
                    text = part["text"]
                    content.append({"type": "text", "text": text})
                    marker = FRAME.fullmatch(text) or ABSOLUTE_FRAME.fullmatch(text)
                    labeled = marker[1] if marker else None
                elif kind == "image_url":
                    digest = asset_id(part["image_url"].get("url"))
                    if not digest:
                        content.append({"type": "image", "frame": None})
                        continue
                    ref = labeled if labeled in frames else by_asset.get(digest)
                    if not ref:
                        ref = "image-" + digest[:16]
                        frames[ref] = {"id": ref, "video_time": None, "image": part["image_url"]["url"]}
                        by_asset[digest] = ref
                    content.append({"type": "image", "frame": ref})
                    labeled = None
                else:
                    content.append({"type": kind})
        else:
            content = parts
        projected = {"role": message["role"], "content": content}
        for field in ("name", "tool_calls", "tool_call_id"):
            if field in message:
                projected[field] = message[field]
        key = json_bytes(projected)
        if key not in interned:
            interned[key] = len(bank)
            bank.append(projected)
        saved.append(interned[key])
    return saved


def read_trace(case, directory, frames):
    bank = []
    interned = {}
    turns = {}
    jobs = {}
    other = []
    by_asset = {digest: frame_id for frame_id, frame in frames.items() if (digest := asset_id(frame["image"]))}
    base_mono = None

    def compact(event, kind, fields):
        data = {field: event[field] for field in fields if field in event}
        data.update(kind=kind, seq=event["seq"], wall=round(event["monotonic"] - base_mono, 3))
        return data

    with (directory / "trace/events.jsonl").open("rb") as stream:
        for line in stream:
            prefix = line[:190]
            matched = EVENT.search(prefix)
            if not matched or (kind := matched[1].decode()) not in KINDS:
                continue
            if kind.startswith("http_") and not any(b'"module": "' + group + b'"' in prefix for group in
                                                   (b"foreground", b"memory")):
                continue
            e = json.loads(line)
            if base_mono is None:
                base_mono = e["monotonic"]
            ident = e.get("turn_id")
            if kind in ("foreground_request", "memory_request", "foreground_turn_skipped"):
                actor = "memory" if kind == "memory_request" else "foreground"
                turn = turns.setdefault(ident, compact(e, actor, ("turn_id", "video_time")))
                turn.setdefault("attempts", [])
                turn.setdefault("events", [])
                if kind == "foreground_turn_skipped":
                    turn["events"].append(compact(e, kind, ("reason", "error", "video_time")))
                    continue
                source, frame_ids = observation(e)
                attempt = compact(e, "request", ("attempt",))
                attempt.update(input=source, frames=e.get("reviewed_frame_ids", frame_ids))
                if kind == "foreground_request":
                    turn["video_time"] = source.get("time", turn.get("video_time"))
                turn["attempts"].append(attempt)
                continue
            if kind == "job_queued":
                job = compact(e, kind, ("turn_id", "video_time", "arguments", "task_id", "status", "depends_on"))
                job.update(tool=e["kind"], id=e["id"], events=[])
                jobs[job["id"]] = job
                continue
            if kind in ("worker_request", "worker_result", "worker_error", "worker_failed", "worker_skipped"):
                job = jobs.get(e.get("job_id"))
                if job is not None:
                    fields = ("module", "result", "error", "error_code", "status")
                    detail = compact(e, kind, fields)
                    if kind == "worker_request" and isinstance(e.get("payload"), dict):
                        detail["input"] = {key: e["payload"][key] for key in
                                           ("video_time", "context_checkpoint", "result_ids", "window_memory")
                                           if key in e["payload"]}
                    job["events"].append(detail)
                continue
            if ident not in turns:
                if kind in ("user_input", "end_of_stream_completed", "session_closed"):
                    other.append(compact(e, kind, ("input_id", "text", "video_time", "status", "rounds")))
                continue
            turn = turns[ident]
            attempts = turn["attempts"]
            if kind == "http_request":
                request = e["request"]
                if not attempts:
                    attempts.append(compact(e, kind, ("attempt",)))
                call = {"settings": {key: request[key] for key in
                          ("model", "temperature", "max_tokens", "response_format", "chat_template_kwargs", "stream")
                          if key in request},
                        "messages": wire_messages(request.get("messages", []), bank, interned, frames, by_asset)}
                attempts[-1].setdefault("http", []).append(call)
            elif kind in ("http_response", "http_error"):
                if attempts and attempts[-1].get("http"):
                    call = attempts[-1]["http"][-1]
                    response = compact(e, kind, ("status_code", "elapsed_ms", "error"))
                    wire = e.get("response")
                    if isinstance(wire, dict):
                        response["choices"] = wire.get("choices", [])
                        response["usage"] = wire.get("usage")
                        if "error" in wire:
                            response["error"] = wire["error"]
                    call["response"] = response
            else:
                turn["events"].append(compact(e, kind, (
                    "video_time", "response", "usage", "elapsed_ms", "text", "task_ids", "source_input_ids",
                    "receipt_id", "error", "errors", "reason", "attempt", "operations", "tasks",
                    "before_frames", "after_frames", "previous_cutoff", "memory_published_through", "records",
                    "reviewed_camera_frames", "semantic_coverage", "trigger",
                )))
    events = sorted([*turns.values(), *jobs.values(), *other], key=lambda item: item["seq"])
    time = 0
    for event in events:
        if event.get("video_time") is not None:
            time = event["video_time"]
        event["t"] = time
    case["trace"] = events
    case["messages"] = bank


def tile(item, directory):
    ref, frame = item
    digest = asset_id(frame["image"])
    if digest:
        path = directory / "trace" / "assets" / digest
        if path.is_file():
            with Image.open(path) as image:
                image.draft("RGB", (TILE[0] * 2, TILE[1] * 2))
                converted = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), tuple(TILE[:2]))
            return ref, frame["video_time"], converted
    return ref, frame["video_time"], None


def frames_to_atlas(case, directory, frames, archive, pool):
    width, height, cols, rows = TILE
    capacity = cols * rows
    index = 0
    sheet = None
    refs = {}
    ordered = sorted(frames.items(), key=lambda item: (item[1]["video_time"] is None,
                                                       item[1]["video_time"] or 0, item[0]))

    def save_sheet(image, order):
        content = BytesIO()
        image.save(content, "WEBP", quality=43, method=2)
        add(archive, f"media/{case['id']:04d}-{order:02d}.webp", content.getvalue())

    for name, time, preview in pool.map(lambda pair: tile(pair, directory), ordered):
        if preview is None:
            refs[name] = [time, None]
            continue
        slot = index % capacity
        if slot == 0:
            sheet = Image.new("RGB", (width * cols, height * rows), (24, 30, 29))
        left = (slot % cols) * width + (width - preview.width) // 2
        top = (slot // cols) * height + (height - preview.height) // 2
        sheet.paste(preview, (left, top))
        refs[name] = [time, index]
        if slot + 1 == capacity:
            save_sheet(sheet, index // capacity)
        index += 1
    if index % capacity:
        save_sheet(sheet, index // capacity)
    case["frame_index"] = refs
    return index


def main():
    overview = []
    stats = Counter()
    with open_tar(fileobj=sys.stdout.buffer, mode="w|gz", compresslevel=2) as archive:
        with ThreadPoolExecutor(max_workers=8) as pool:
            def export(case, directory):
                frames = read_windows(case, directory, None)
                snapshot_windows(case, directory)
                read_trace(case, directory, frames)
                stats["frames"] += frames_to_atlas(case, directory, frames, archive, pool)
                stats["turns"] += sum(item["kind"] in ("foreground", "memory") for item in case["trace"])
                stats["snapshots"] += sum("snapshot" in window for window in case["windows"])
                overview.append({key: case[key] for key in ("id", "q", "outcome", "pred", "truth", "duration")})
                overview[-1].update(calls=len(case["calls"]), windows=len(case["windows"]))
                add(archive, f"data/{case['id']:04d}.json.gz", gzip.compress(json_bytes(case), compresslevel=4))
                for key in ("trace", "messages", "windows", "frame_index"):
                    case.pop(key)

            data = collect(export)
        data["cases"] = overview
        data["tile"] = TILE
        data["stats"] = stats
        add(archive, "archive.json", json_bytes(data))


if __name__ == "__main__":
    main()

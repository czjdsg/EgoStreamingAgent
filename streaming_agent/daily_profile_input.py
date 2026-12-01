"""Export a closed recording's memory and original frames for profile consolidation."""

from contextlib import closing
from hashlib import sha256
import json
import os
import re
import shutil
import sqlite3

from .consolidated_profile import frame_name
from .real_time import iso


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def stage_image(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)


def export_recording(recording, workspace, timezone):
    """Expose every logical memory record, with media indexed separately."""
    frame_index, memory_files, observation_files = {}, [], []

    def register(session, frame_id, video_time, captured_at, digest, mime, source):
        recording.require_inside(source)
        if not source.is_file():
            raise ValueError(f"Original frame {session}/{frame_id} is missing")
        key = "frame-" + sha256(json.dumps([recording.day, session, frame_id]).encode()).hexdigest()[:32]
        frame = {
            "day": recording.day, "session_id": session, "frame_id": frame_id,
            "time": iso(captured_at, timezone) if captured_at is not None else None,
            "video_time": video_time, "sha256": digest, "mime_type": mime,
        }
        relative = "frames/" + frame_name(frame)
        if old := frame_index.get(key):
            if old["sha256"] != digest or old["video_time"] != video_time:
                raise ValueError(f"Conflicting original frame {session}/{frame_id}")
            if frame["time"] is not None:
                old["time"] = frame["time"]
            return
        stage_image(source, workspace / relative)
        frame_index[key] = {**frame, "path": relative}

    memory = recording.path / "memory"
    database = memory / "evidence.sqlite"
    recording.require_inside(database)
    if database.is_file():
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            clock = "m.captured_at" if "am_frames" in tables else "NULL"
            join = (
                " LEFT JOIN am_frames AS m ON m.session=f.session AND m.frame_id=f.id"
                if "am_frames" in tables else ""
            )
            for row in db.execute(
                "SELECT f.session,f.id,f.ts,f.sha256,f.mime," + clock + " FROM frames AS f" + join
            ):
                session, ident, seconds, digest, mime, captured_at = row
                register(session, ident, seconds, captured_at, digest, mime, memory / digest)
            for table in sorted(tables):
                if not re.fullmatch(r"(am|ego)_[a-z0-9_]+", table) or table == "am_vectors":
                    continue
                relative = f"memory/{table}.jsonl"
                target = workspace / relative
                target.parent.mkdir(exist_ok=True)
                with target.open("w", encoding="utf-8") as stream:
                    for row in db.execute(f'SELECT * FROM "{table}"'):
                        write_row(stream, {key: row[key] for key in row.keys() if key != "vector"})
                memory_files.append(relative)

    for path in sorted(memory.rglob("*")):
        if path.suffix.lower() not in {".json", ".jsonl", ".md", ".txt", ".csv"}:
            continue
        recording.require_inside(path)
        if path.is_file():
            relative = "memory_files/" + path.relative_to(memory).as_posix()
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            memory_files.append(relative)

    wanted = ("frame_observed", "user_input", "transcript_segment_closed")
    markers = tuple(f'"event": "{name}"'.encode() for name in wanted)
    for events in sorted((recording.path / "sessions").glob("*/events.jsonl")):
        recording.require_inside(events)
        session = events.parent.name
        relative = f"observations/{session}.jsonl"
        target = workspace / relative
        target.parent.mkdir(exist_ok=True)
        with events.open("rb") as source, target.open("w", encoding="utf-8") as transcript:
            for line in source:
                if not any(marker in line[:256] for marker in markers):
                    continue
                row = json.loads(line)
                if row["event"] == "frame_observed":
                    frame = row["frame"]
                    image = frame["image"]
                    digest = image["sha256"]
                    register(session, frame["id"], frame["video_time"], frame.get("captured_at"),
                             digest, image["mime_type"], events.parent / "assets" / digest)
                elif row["event"] in wanted:
                    write_row(transcript, row)
        observation_files.append(relative)

    with (workspace / "frame_index.jsonl").open("w", encoding="utf-8") as stream:
        for ident, frame in sorted(frame_index.items()):
            write_row(stream, {"evidence_id": ident, **frame})
    manifest = {
        "day": recording.day, "frame_index": "frame_index.jsonl",
        "memory_files": memory_files, "observation_files": observation_files,
    }
    (workspace / "recording.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return frame_index

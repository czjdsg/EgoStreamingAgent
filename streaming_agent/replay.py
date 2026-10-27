"""Replay JSONL inputs or a local video through the same controller used by the API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import mimetypes
import time
import uuid
from collections import Counter
from pathlib import Path

from .audio_input import CausalWavReader
from .agent_context import AgentConfig
from .foreground import ForegroundClient
from .settings import add_feature_arguments, profile_store, resolve_settings
from .runtime import OnlineInbox, Session
from .types import AudioChunk, Frame
from .workers import Workers


def jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def file_image(path):
    path = Path(path)
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def inputs_from_jsonl(path):
    for index, row in enumerate(jsonl(path)):
        image = row.get("image")
        if row.get("frame_path"):
            source = Path(row["frame_path"])
            image = file_image(
                source if source.is_absolute() else Path(path).parent / source
            )
        timestamp = float(row["video_time"])
        frame = (
            Frame(
                str(row.get("frame_id", f"f{index}")),
                float(row.get("source_time", timestamp)),
                image,
                row.get("source_index"),
                row.get("captured_at"),
            )
            if image
            else None
        )
        yield {
            "frame": frame,
            "audio": AudioChunk(**row["audio"]) if row.get("audio") else None,
            "video_time": timestamp,
            "text": row.get("text"),
            "request_id": str(row.get("request_id", f"input-{index}")),
            "candidates": row.get("candidates"),
        }


def inputs_from_video(path, instructions=None, fps=1.0, end=None):
    import cv2

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    cap = cv2.VideoCapture(str(path))
    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or native_fps <= 0 or count <= 0:
            raise ValueError("Cannot read video metadata")
        duration = min(count / native_fps, end if end is not None else float("inf"))
        events = {}
        events[duration] = []  # Deliver the causal audio tail at end of stream.
        for i in range(math.ceil(duration * fps)):
            events.setdefault(i / fps, [])
        if instructions:
            for instruction in jsonl(instructions):
                at = float(instruction["video_time"])
                if not 0 <= at < duration:
                    raise ValueError(
                        "Instruction timestamp is outside the replay range"
                    )
                events.setdefault(at, []).append(instruction)
        for at, questions in sorted(events.items()):
            index = min(count - 1, int(math.floor(at * native_fps + 1e-9)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Failed to decode source frame {index}")
            ok, encoded = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
            )
            if not ok:
                raise ValueError("JPEG encoding failed")
            frame = Frame(
                f"video-{index}",
                index / native_fps,
                "data:image/jpeg;base64,"
                + base64.b64encode(encoded.tobytes()).decode(),
                index,
            )
            for qindex, question in enumerate(questions or [{}]):
                yield {
                    "frame": frame,
                    "video_time": at,
                    "text": question.get("text"),
                    "candidates": question.get("candidates"),
                    "request_id": str(
                        question.get("request_id", f"video-{at}-{qindex}")
                    ),
                }
    finally:
        cap.release()


def with_audio(stream, reader):
    """Interleave audio on its own clock, including exact user-question cutoffs."""
    last_time = 0.0
    for item in stream:
        if item.get("audio"):
            raise ValueError("Use either JSONL audio or --audio-wav, not both")
        last_time = item["video_time"]
        chunks = reader.until(last_time, flush=bool(item.get("text")))
        for chunk in chunks:
            yield {
                "audio": chunk,
                "video_time": chunk.end_time,
                "request_id": "audio-" + chunk.id,
            }
        yield item
    for chunk in reader.until(last_time, flush=True):
        yield {
            "audio": chunk,
            "video_time": last_time,
            "request_id": "audio-" + chunk.id,
        }


async def settle(session, timeout):
    """The replay consumer explicitly acknowledges text it consumed, not audio playback."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not await session.wait_idle(max(0, deadline - time.monotonic())):
            return False
        if session.last_decision and session.last_decision["status"] == "error":
            return False
        ready = [j["id"] for j in session.jobs.values() if j["status"] == "ready"]
        if not ready:
            return True
        for receipt in ready:
            session.trace.emit(
                "replay_consumer_receipt", receipt_id=receipt, medium="text_consumer"
            )
            await session.acknowledge(receipt)
    return False


async def run(args):
    settings = resolve_settings(
        json.loads(Path(args.config).read_text()),
        benchmark=args.benchmark,
        visual_memory=args.visual_memory,
        profile_memory=args.profile_memory,
        input_buffer_frames=args.input_buffer_frames,
    )
    output = Path(args.output)
    foreground = ForegroundClient(settings["foreground"])
    workers = Workers(settings, output / "memory")
    profiles = profile_store(settings, output / "profiles")
    session = Session(
        args.session_id or uuid.uuid4().hex,
        foreground,
        workers,
        output / "session",
        AgentConfig(**settings.get("runtime", {})),
        profiles=profiles,
    )
    inbox = OnlineInbox(session) if args.mode == "online" else None
    stream = (
        inputs_from_jsonl(args.inputs)
        if args.inputs
        else inputs_from_video(args.video, args.instructions, args.fps, args.end)
    )
    reader = None
    if args.audio_wav:
        reader = CausalWavReader(
            args.audio_wav,
            chunk_seconds=settings.get("transcription", {}).get("chunk_seconds", 1),
        )
        stream = with_audio(stream, reader)
    pending = []
    started = time.monotonic()
    origin = None
    drained = True
    try:
        session.trace.emit(
            "replay_settings",
            mode=args.mode,
            source=str(args.inputs or args.video),
            sample_fps=args.fps if args.video else None,
            config=settings,
        )
        for item in stream:
            if inbox:
                if origin is None:
                    origin = item["video_time"]
                await asyncio.sleep(
                    max(0, started + item["video_time"] - origin - time.monotonic())
                )
                pending.append(inbox.enqueue(item))
                # Consume ready text while the video continues; do not wait for all workers here.
                for job in list(session.jobs.values()):
                    if job["status"] == "ready":
                        session.trace.emit(
                            "replay_consumer_receipt",
                            receipt_id=job["id"],
                            medium="text_consumer",
                        )
                        await session.acknowledge(job["id"])
            else:
                await session.submit(**item)
                drained = await settle(session, args.timeout)
                if not drained:
                    break
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), args.timeout)
        drained = await settle(session, args.timeout) and drained
        if drained:
            await session.flush_memory()
            drained = await settle(session, args.timeout) and drained
        counts = Counter(e["event"] for e in session.trace.iter_events())
        report = {
            "mode": args.mode,
            "drained": drained,
            "elapsed_wall_s": time.monotonic() - started,
            "state": session.state(),
            "counts": {
                name: counts[name]
                for name in (
                    "frame_observed",
                    "frame_skipped",
                    "foreground_request",
                    "foreground_error",
                    "foreground_interrupted",
                    "context_compacted",
                    "model_silent",
                    "answer_delivered",
                    "worker_error",
                    "asr_audio_received",
                    "transcript_received",
                    "asr_error",
                )
            },
        }
        (output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            json.dumps(
                {"output": str(output), "drained": drained, "counts": report["counts"]},
                ensure_ascii=False,
            )
        )
    finally:
        if reader:
            reader.close()
        if inbox:
            await inbox.close()
        await session.close()
        await foreground.close()
        await workers.close()
        profiles.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_feature_arguments(parser)
    parser.add_argument("--config", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--inputs",
        help="JSONL: video_time, frame_path or image, optional text/candidates",
    )
    source.add_argument("--video", help="Local video; sample by source timestamps")
    parser.add_argument(
        "--instructions", help="JSONL: video_time, text, optional request_id"
    )
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument(
        "--audio-wav",
        help="Video-aligned mono PCM16/16k WAV; continuously transcribed as input",
    )
    parser.add_argument("--end", type=float)
    parser.add_argument("--output", required=True, help="A fresh run directory")
    parser.add_argument("--session-id")
    parser.add_argument("--mode", choices=["offline", "online"], default="offline")
    parser.add_argument("--timeout", type=float, default=600)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()

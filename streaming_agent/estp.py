"""ESTP sequential replay using the existing JSON ReAct Session.

Official sample boundaries and user query times schedule the replay. Answer text,
answer windows and task-type labels never enter model observations. Source frames
are sampled at a fixed rate; scoring timestamps are actual observation cutoffs.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import time

from .agent_context import AgentConfig
from .foreground import ForegroundClient
from .runtime import HarnessError, Session
from .settings import profile_store, resolve_settings
from .types import Frame
from .wearable import dump
from .workers import Workers

ANNOTATIONS = {"sq": "estp_bench_sq.json", "cq": "estp_bench_cq_v3.json"}
TASK_INSTRUCTIONS = """Use ONE ongoing mode=guidance task, including requests saying "when"/"remind me".
Before the first question keep tasks empty. At that question add guidance with a new task_id;
later questions update the SAME task's text AND mode=guidance before any trigger.
Answer only when new evidence makes it useful: with pending=[] and armed=true, trigger plus
speech (add/update may precede both in that output); continue an existing event without trigger.
Guidance rearms automatically. Keep it active for the entire stream, without terminate/rearm.
Otherwise stay silent. Retain earlier dialogue; avoid repeated answers and benchmark tags/timestamps.
"""


def normalized_conversation(qa):
    conv = copy.deepcopy(qa["conversation"])
    for entry in conv:
        if "time" not in entry:
            entry["time"] = (entry["start_time"] + entry["end_time"]) / 2
    return sorted(conv, key=lambda e: e["time"])


def sample_boundary(subset, qa):
    """Match the official native frame_by_frame entry, including CQ's max_time."""
    conv = normalized_conversation(qa)
    start = float(qa.get("clip_start_time", qa.get("start_time")))
    end = float(qa.get("clip_end_time", qa.get("end_time")))
    users = [
        (float(e["time"]), e["content"]) for e in conv if e["role"].lower() == "user"
    ]
    if subset == "sq":
        questions = (
            [(float(qa.get("question_time", start)), qa["question"])]
            if "question" in qa
            else users[:1]
        )
    elif subset == "cq":
        questions = users
    else:
        raise ValueError("Unknown ESTP subset")
    if not questions or any(
        not isinstance(q, str) or not q.strip() for _, q in questions
    ):
        raise ValueError("ESTP sample has no valid user question")
    maximum = float(conv[-1]["end_time"])
    begin = min([start] + [t for t, _ in questions])
    finish = min(end, maximum) if subset == "sq" else maximum
    if (
        not all(
            math.isfinite(t) and t >= 0
            for t in [begin, finish, *[t for t, _ in questions]]
        )
        or finish < begin
        or any(t > finish for t, _ in questions)
    ):
        raise ValueError("Invalid ESTP sample/query time range")
    return {
        "start": begin,
        "end": finish,
        "declared_start": start,
        "declared_end": end,
        "boundary_policy": "official_native_frame_by_frame",
        "questions": [{"time": t, "text": q} for t, q in questions],
    }


def load_examples(annotation_root, video_root, subset):
    path = Path(annotation_root) / ANNOTATIONS[subset]
    raw = path.read_bytes()
    data = json.loads(raw)
    result = []
    for video, clips in data.items():
        if Path(video).name != video:
            raise ValueError("Video ID must be a basename")
        for clip, qas in clips.items():
            for index, qa in enumerate(qas):
                key = f"{subset}|{video}|{clip}|{index}"
                item = {
                    "key": key,
                    "id": hashlib.sha256(key.encode()).hexdigest()[:24],
                    "subset": subset,
                    "video_uid": video,
                    "clip_uid": clip,
                    "qa_index": index,
                    "task_type": qa["Task Type"].strip(),
                    "video_path": str(Path(video_root) / (video + ".mp4")),
                    "annotation_sha256": hashlib.sha256(raw).hexdigest(),
                }
                try:
                    item.update(sample_boundary(subset, qa))
                except (ValueError, KeyError, TypeError) as exc:
                    item["input_error"] = f"{type(exc).__name__}: {exc}"
                result.append(item)
    return result


def observations(item, *, fps=1.0, batch=1, source_fps=2.0, nframes=None):
    """Fixed clip-anchored grid; flush at user times, never at gold-answer windows."""
    if item.get("input_error"):
        raise ValueError(item["input_error"])
    if type(batch) is not int or batch < 1 or not 0 < fps <= source_fps:
        raise ValueError("Invalid input batch or sampling rate")
    start, end = item["start"], item["end"]
    ticks = [start + i / fps for i in range(math.floor((end - start) * fps + 1e-8) + 1)]
    frames = []
    for t in ticks:
        index = math.floor(t * source_fps + 1e-8)
        if nframes is not None:
            if index >= nframes and t <= nframes / source_fps + 1e-6:
                index = nframes - 1
            if not 0 <= index < nframes:
                raise ValueError("Sample exceeds the actual source video")
        if not frames or index != frames[-1]["index"]:
            frames.append(
                {"time": t, "source_time": index / source_fps, "index": index}
            )
    events = [(q["time"], q["text"]) for q in item["questions"]]
    if not events or events[-1][0] < end:
        events.append((end, None))
    result, cursor = [], 0
    for cutoff, text in events:
        stop = cursor
        while stop < len(frames) and frames[stop]["time"] <= cutoff + 1e-8:
            stop += 1
        pending = frames[cursor:stop]
        chunks = [pending[i : i + batch] for i in range(0, len(pending), batch)]
        text_attached = False
        for i, chunk in enumerate(chunks):
            last = i == len(chunks) - 1
            coincides = last and abs(chunk[-1]["time"] - cutoff) <= 1e-8
            result.append(
                {
                    "time": chunk[-1]["time"],
                    "text": text if coincides else None,
                    "frames": chunk,
                }
            )
            text_attached = coincides and text is not None
        if text is not None and not text_attached:
            result.append({"time": cutoff, "text": text, "frames": []})
        cursor = stop
    if cursor != len(frames):
        raise ValueError("Input plan left frames unobserved")
    return result


class SequentialVideo:
    def __init__(self, path):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError("Cannot open ESTP source video")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.nframes = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(self.fps) or self.fps <= 0 or self.nframes < 1:
            raise ValueError("Invalid video metadata")
        self.current = None

    def load(self, steps):
        result = []
        for step in steps:
            target = step["index"]
            if self.current is None:
                self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, target)
                if abs(self.cap.get(self.cv2.CAP_PROP_POS_FRAMES) - target) > 0.01:
                    raise ValueError("Source seek did not reach the requested index")
                self.current = target - 1
            if target <= self.current:
                raise ValueError(
                    "Source frames must be consumed once in increasing order"
                )
            while self.current < target:
                if not self.cap.grab():
                    raise ValueError("Video ended before the requested frame")
                self.current += 1
            ok, image = self.cap.retrieve()
            if not ok:
                raise ValueError("Could not decode source frame")
            height, width = image.shape[:2]
            scale = min(1.0, math.sqrt(262144 / (height * width)))
            if scale < 1:
                image = self.cv2.resize(
                    image, (round(width * scale), round(height * scale))
                )
            ok, encoded = self.cv2.imencode(
                ".jpg", image, [self.cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if not ok:
                raise ValueError("Could not encode sampled frame")
            result.append(
                Frame(
                    f"f{target}",
                    step["source_time"],
                    "data:image/jpeg;base64," + base64.b64encode(encoded).decode(),
                    target,
                )
            )
        return result

    def close(self):
        self.cap.release()


async def drain(session, timeout, *, on_delivery=None):
    replies = []
    deadline = None if timeout is None else time.monotonic() + timeout
    for _ in range(session.config.max_result_turns + 2):
        remaining = None if deadline is None else max(0, deadline - time.monotonic())
        if not await session.wait_idle(remaining, include_tools=False):
            raise TimeoutError("ESTP model/tools exceeded sample budget")
        ready = [
            j
            for j in session.jobs.values()
            if j["kind"] == "answer" and j["status"] == "ready"
        ]
        for job in ready:
            # Record every delivered utterance without model-selected speech labels.
            # Silence has no answer job. Never substitute a model-mentioned historical time.
            reply = {
                "role": "assistant",
                "content": job["result"]["text"],
                "time": job["video_time"],
                "job_id": job["id"],
            }
            await session.acknowledge(job["id"])
            replies.append(reply)
            if on_delivery is not None:
                await on_delivery(reply)
        if session.last_decision and session.last_decision["status"] == "error":
            raise HarnessError(
                session.last_decision.get("error_code", "foreground_error"),
                session.last_decision["error"],
            )
        if not ready:
            return replies
    raise RuntimeError("ESTP reply delivery loop did not settle")


async def run_sample(
    item, settings, directory, *, timeout=86400, max_observations=None
):
    directory = Path(directory)
    if (directory / "report.json").exists():
        raise FileExistsError("Use a fresh attempt directory; preserve previous traces")
    directory.mkdir(parents=True, exist_ok=True)
    report = {
        "id": item["id"],
        "key": item["key"],
        "subset": item["subset"],
        "status": "running",
        "observations": [],
        "inference_seconds": 0.0,
        "sample_budget_seconds": timeout,
        "audio": "disabled",
    }
    prediction = {"id": item["id"], "key": item["key"], "utterances": []}
    session = foreground = workers = profile = reader = None
    begin = time.monotonic()
    try:
        settings = resolve_settings(settings)
        settings["foreground"]["task_instructions"] = TASK_INSTRUCTIONS
        settings["transcription"] = None
        settings["profile_memory"] = {
            "directory": str(directory / "profile"),
            "profile_id": "sample",
        }
        config = AgentConfig(**settings["runtime"])
        reader = SequentialVideo(item["video_path"])
        plan = observations(
            item,
            fps=settings["sampling"]["fps"],
            batch=config.input_buffer_frames,
            source_fps=reader.fps,
            nframes=reader.nframes,
        )
        dump(directory / "observation_plan.json", plan)
        report.update(
            start=item["start"],
            end=item["end"],
            frame_fps=settings["sampling"]["fps"],
            input_buffer_frames=config.input_buffer_frames,
            context_frame_budget=config.context_frame_budget,
            expected_observations=len(plan),
            expected_frames=sum(len(o["frames"]) for o in plan),
            source_fps=reader.fps,
            source_frames=reader.nframes,
            question_count=len(item["questions"]),
            boundary_policy=item["boundary_policy"],
            model=settings["foreground"]["model"],
            visual_memory_enabled=config.visual_memory_enabled,
            profile_memory_enabled=config.profile_memory_enabled,
        )
        dump(
            directory / "execution_settings.json",
            {
                "runtime": config.__dict__,
                "sampling": settings["sampling"],
                "foreground_temperature": settings["foreground"].get("temperature", 1.0),
                "foreground": {
                    k: settings["foreground"].get(k)
                    for k in [
                        "model",
                        "output_format",
                        "max_tokens",
                        "compaction_max_tokens",
                        "transport_attempts",
                        "image_transport",
                        "task_instructions",
                    ]
                },
                "source_files_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in Path(__file__).parent.glob("*.py")
                },
            },
        )
        foreground = ForegroundClient(settings["foreground"])
        workers = Workers(settings, directory / "evidence")
        profile = profile_store(settings, directory / "profile")
        session = Session(
            "sample", foreground, workers, directory / "trace", config, profiles=profile
        )

        def save_progress():
            report.update(session.skip_report())
            dump(directory / 'prediction.json', prediction)
            dump(directory / 'progress.json', report)

        async def persist_delivery(reply):
            prediction['utterances'].append(reply)
            if report.get('tool_tail', {}).get('status') == 'running':
                report['tool_tail']['utterances'].append(reply)
            save_progress()

        for index, observation in enumerate(plan):
            if max_observations is not None and index >= max_observations:
                report["status"] = "preflight_partial"
                break
            frames = reader.load(observation["frames"])
            remaining = None if timeout is None else timeout - report["inference_seconds"]
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Per-sample inference budget exhausted")
            started = time.monotonic()
            try:
                async with asyncio.timeout(remaining):
                    await session.submit(
                        frames=frames,
                        text=observation["text"],
                        video_time=observation["time"],
                        request_id=f"observation-{index}",
                        end_of_stream=index == len(plan) - 1,
                    )
                    replies = await drain(session,
                        None if remaining is None else remaining - (time.monotonic() - started),
                        on_delivery=persist_delivery)
            finally:
                report["inference_seconds"] += time.monotonic() - started
            report.update(session.skip_report())
            report["observations"].append(
                {
                    "index": index,
                    "video_time": observation["time"],
                    "frame_ids": [f.id for f in frames],
                    "source_times": [f.video_time for f in frames],
                    "user_input": observation["text"],
                    "replies": len(replies),
                    "foreground_turns": session.turn_count,
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
            save_progress()
        else:
            tail_start = time.monotonic()
            tail_base_turns = session.turn_count
            inference_before_tail = report['inference_seconds']
            remaining = None if timeout is None else timeout - inference_before_tail
            report['tool_tail'] = {'status': 'running', 'rounds': 0, 'utterances': []}

            async def finish_round(remaining):
                report['tool_tail']['rounds'] = session.turn_count - tail_base_turns
                try:
                    await drain(session, remaining, on_delivery=persist_delivery)
                finally:
                    report['inference_seconds'] = inference_before_tail + time.monotonic() - tail_start
                    save_progress()

            try:
                result = await session.finish_stream(timeout=remaining, on_round=finish_round)
                report['tool_tail'].update(result)
            except Exception as exc:
                report['tool_tail'].update(status='failed', error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                report['inference_seconds'] = inference_before_tail + time.monotonic() - tail_start
                report['tool_tail']['elapsed_seconds'] = time.monotonic() - tail_start
                save_progress()
            report["status"] = "completed"
    except Exception as exc:
        report.update(
            status="failed",
            error_code=getattr(exc, "code", "evaluation_error"),
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if session:
            report.update(session.skip_report())
            report["model_calls"] = session.model_calls
            report["tool_errors"] = [
                {"id": j["id"], "kind": j["kind"], "error": j.get("error")}
                for j in session.jobs.values()
                if j["status"] == "failed"
            ]
            await session.close()
        if reader:
            reader.close()
        if profile:
            profile.close()
        if foreground:
            await foreground.close()
        if workers:
            await workers.close()
        report["wall_seconds"] = time.monotonic() - begin
        dump(directory / "prediction.json", prediction)
        dump(directory / "report.json", report)
    return prediction, report

"""Event-driven first-person assistant: one foreground model, asynchronous tools.

Input ingestion never waits for inference. User steering invalidates an in-flight
turn; video arrivals coalesce without cancelling useful work. Task/reply state is
validated before committing. Invalid arguments of a known tool become failed
receipts without execution; other valid actions remain independent.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from .agent_context import AgentConfig, PromptHistory, estimate_tokens
from .agent_protocol import PROTOCOL_VERSION, PROMPT_REVISION, ContractError, tool_argument_issues, validate
from .protocol_errors import describe_issues, repair_feedback
from .foreground import AgentOutput, compaction_message, observation_message
from .action_binding import bind_actions
from .memory_recording import RecordUpdateError
from .observations import (
    collect_state,
    observation_delta,
    remember_actions,
    result_metadata,
    model_result,
)
from .profile_memory import DisabledProfileMemory, ProfileMemory
from .trace import Trace, WIRE_CONTEXT
from .types import MODES
from .memory_schema import MEMORY_TOOLS, MEMORY_READ_TOOLS, memory_ids
from .memory_images import visible_crop
from .memory_schedule import MemorySchedule
from .real_time import CaptureClock, iso
from .task_contract import task_repair_state

READ_TOOLS = {*MEMORY_READ_TOOLS, "image_crop", "read_result"}
# Task tools retain the evidence cutoff of their in-flight work. Tool progress
# never gates task completion, and active standing tasks can reply directly.
TASK_TOOLS = {"delegate", *(READ_TOOLS - {'read_result'})}
RESULT_TOOLS = TASK_TOOLS | {'read_result'}
RUNTIME_REVISION = 'autonomous-tasks-20261103'


class HarnessError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Session:
    def __init__(
        self, session_id, foreground, workers, directory, config=None, *, profiles=None
    ):
        if not session_id or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for c in session_id
        ):
            raise ValueError("Use a simple alphanumeric session ID")
        self.id, self.foreground, self.workers = session_id, foreground, workers
        self.config = config or AgentConfig()
        self.hierarchy = self.config.hierarchical_memory_enabled and getattr(
            workers, "hierarchical", False
        )
        self.activity_memory = self.hierarchy and getattr(workers,'activity_based',False)
        self.window_memory = self.activity_memory and self.config.memory_on_rotation
        if self.config.structured_handoff_enabled and not self.hierarchy:
            raise ValueError("Structured handoff requires hierarchy-capable workers")
        self.capture_clock = CaptureClock(
            self.config.real_time_enabled,
            self.config.real_time_injection,
            self.config.real_time_timezone,
            self.config.real_time_origin,
            self.config.real_time_source,
        )
        self.trace = Trace(directory, session_id)
        self.profiles = (
            (profiles or ProfileMemory(Path(directory).parent / "profiles"))
            if self.config.profile_memory_enabled
            else DisabledProfileMemory()
        )
        self.owns_profiles = profiles is None
        self.lock = asyncio.Lock()
        self.slots = asyncio.Semaphore(self.config.background_concurrency)
        self.closed = False
        self.video_time = 0.0
        self.pending_frames, self.frame_hashes, self.audio_hashes = [], {}, {}
        self.derived_frame_metadata = {}
        self.inputs, self.handled_inputs, self.requests = {}, set(), {}
        self.instructions, self.jobs, self.receipts = {}, {}, {}
        self.dialogue = []
        self.prompt = PromptHistory(self.config)
        self.memory_schedule = MemorySchedule(None if self.window_memory else self.config.memory_update_interval_rounds)
        self.memory_flush_requested = False
        self.generation = self.work_seq = self.turn_count = self.event_count = (
            self.answer_count
        ) = 0
        # Execution identity belongs to the session, never to the model/history.
        self.tool_count = 0
        self.model_calls = {"foreground": 0, "compaction": 0}
        if self.window_memory:
            self.model_calls['memory'] = 0
        self.internal_turns = 0
        self.question_continuations = set()
        self.last_decision = None
        self.skipped_turns = []
        self.runner = self.inflight = None
        self.reasons, self.waiters = [], []
        self.last_observation_call = 0.0
        self.transcription = None
        if getattr(workers, "transcriber", None):
            from .transcription import TranscriptionStream

            self.transcription = TranscriptionStream(
                workers.transcriber, self.trace, self._asr_updated
            )
        available = getattr(
            workers,
            "available_tools",
            ["delegate", "keyframe_write", "memory_retrieve", "memory_inspect"],
        )
        enabled_tools = ["delegate", "read_result", "image_crop"]
        if self.config.visual_memory_enabled:
            enabled_tools += (
                ["memory_retrieve", "memory_inspect", "memory_browse"]
                if self.hierarchy
                else ["memory_retrieve", "memory_inspect"]
            )
        if self.config.profile_memory_enabled:
            enabled_tools += ["profile_search"]
        self.model_settings = {
            "features": {
                "visual_memory": self.config.visual_memory_enabled,
                "profile_memory": self.config.profile_memory_enabled,
                "asr": self.transcription is not None,
                "hierarchical_memory": self.hierarchy,
                "activity_memory": self.activity_memory,
                "window_memory": self.window_memory,
                "model_memory_images": False,
                "structured_handoff": self.config.structured_handoff_enabled,
                "real_time_index": self.config.real_time_enabled,
                "real_time_injection": self.config.real_time_injection,
            },
            "enabled_tools": [
                name
                for name in enabled_tools
                if name in available
                or name in {"profile_search", "read_result", "image_crop"}
            ],
            "limits": {
                "active_tasks": self.config.max_active_tasks,
                "tools": self.config.max_jobs,
                "autonomous_turns": self.config.max_result_turns,
            },
        }
        self.system_settings = {
            "role": "system",
            "content": "Session settings: "
            + json.dumps(self.model_settings, sort_keys=True),
        }
        self.trace.emit(
            "session_started",
            implementation="streaming_agent_react_v1",
            protocol_version=PROTOCOL_VERSION,
            prompt_revision=PROMPT_REVISION,
            runtime_revision=RUNTIME_REVISION,
            config=asdict(self.config),
            profile_id=self.profiles.profile_id,
        )

    @property
    def decision_count(self):
        return (
            self.turn_count
        )  # Compatibility telemetry, not a separate decision-model call.

    def _task_view(self, task, *, cutoff=None):
        result = {k: copy.deepcopy(v) for k, v in task.items() if k != "pending"}
        if cutoff is not None and "work_notes" in result:
            result["work_notes"] = [
                n
                for n in result["work_notes"]
                if n["revision"] == task["revision"] and n["video_time"] <= cutoff
            ]
        result["pending"] = (
            [{k: v for k, v in task["pending"].items() if k in {"id", "video_time"}}]
            if task.get("pending")
            else []
        )
        return result

    def _job_view(self, job, *, cutoff=None):
        view = {
            k: copy.deepcopy(job[k])
            for k in (
                "id",
                "kind",
                "status",
                "task_id",
                "revision",
                "video_time",
                "depends_on",
                "arguments",
                "event_id",
                "task_revisions",
                "event_ids",
                "termination_task_ids",
                "waiting_task_ids",
                "storage_committed",
            )
            if k in job
        }
        if "error" in job:
            view["error"] = job["error"]
        if "error_details" in job:
            view["error_details"] = copy.deepcopy(job["error_details"])
        if "result" in job and (cutoff is None or job["video_time"] <= cutoff):
            result = result_metadata(job["result"])
            text = json.dumps(result, ensure_ascii=False)
            view["result_preview"] = text[: self.config.result_preview_chars]
            view["result_chars"] = len(text)
            view["truncated"] = len(text) > self.config.result_preview_chars
        return view

    def _audio(self, cutoff):
        if not self.transcription:
            return [], {"mode": "disabled", "pending": [], "failed": []}
        return self.transcription.evidence(cutoff)[
            -self.config.audio_context_segments :
        ], self.transcription.status(cutoff)

    def state(self):
        evidence, status = self._audio(self.video_time)
        return self.trace.externalize(
            {
                "session_id": self.id,
                "protocol_version": PROTOCOL_VERSION,
                "runtime_revision": RUNTIME_REVISION,
                "closed": self.closed,
                "controller": "single_foreground_react",
                "video_time": self.video_time,
                "turn_count": self.turn_count,
                "decision_count": self.turn_count,
                "model_calls": self.model_calls,
                "memory_schedule": self.memory_schedule.state()
                if self.hierarchy
                else None,
                "memory_retrieval": {
                    "visibility": "archived_context_only",
                    "published_through": (self.prompt.checkpoint or {}).get("cutoff"),
                } if self.hierarchy else None,
                "instructions": [
                    self._task_view(t) for t in self.instructions.values()
                ],
                "audio_evidence": evidence,
                "audio_input": status,
                "jobs": [self._job_view(j) for j in self.jobs.values()],
                "last_decision": self.last_decision,
                **self.skip_report(),
                "pending_input_ids": [
                    uid for uid in self.inputs if uid not in self.handled_inputs
                ],
                "context": {
                    "checkpoint": self.prompt.checkpoint,
                    "retained_turns": len(self.prompt.turns),
                    "resident_frame_ids": sorted(self.prompt.frame_ids()),
                    "compaction_trigger": "frame_count_only",
                    "compaction_scope": "full_context",
                    "frame_budget": self.config.context_frame_budget,
                    "estimated_tokens": estimate_tokens(self.prompt.messages()),
                    "estimate_method": "utf8_bytes_div3_images1024",
                    "estimate_role": "diagnostic_only",
                },
                "input_buffer": {
                    "capacity_frames": self.config.input_buffer_frames,
                    "pending_frame_ids": [f.id for f in self.pending_frames],
                    "overflow_policy": "keep_latest_pending_and_trace_skips",
                },
                "profile_memory": self.profiles.index(),
                "latest_seq": self.trace.sequence,
                "features": {
                    "visual_memory": self.config.visual_memory_enabled,
                    "profile_memory": self.config.profile_memory_enabled,
                },
            }
        )

    def _checkpoint(self):
        temporary = self.trace.directory / "state.json.tmp"
        temporary.write_text(
            json.dumps(self.state(), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )
        temporary.replace(self.trace.directory / "state.json")

    def _capture(self, cutoff):
        return {
            "video_time": cutoff,
            "frames": [
                f.to_dict() for f in self.pending_frames if f.video_time <= cutoff
            ],
            "history": self.prompt.fork(cutoff),
        }

    def _context_capacity(self):
        # Retrieved originals/crops do not consume the camera-window cadence.
        return self.config.context_frame_budget + (
            self.config.extra_image_budget if self.window_memory else 0)

    def _tool_image_budget(self):
        return min(self.config.extra_image_budget, self._context_capacity())

    def _extra_image_ids(self, history):
        # Frozen task branches may retain a camera window after the live
        # schedule has advanced. Classify against this branch's own boundary.
        retired = history.checkpoint['cutoff'] if history.checkpoint else float('-inf')
        return {fid for fid in history.frame_ids()
                if fid not in self.memory_schedule.pending
                and (fid not in self.frame_hashes or self.frame_hashes[fid][0] <= retired)}

    def _context_over_budget(self, history, incoming=0):
        return len(history.frame_ids()) + incoming > self._context_capacity()

    async def save_checkpoint(self, path, *, progress=None):
        """Persist an idle session and matching memory database snapshots."""
        from .checkpoints import save
        async with self.lock:
            return save(self, path, progress)

    def restore_checkpoint(self, path):
        """Restore into a fresh Session/store; completed tools are never rerun."""
        from .checkpoints import restore
        if self.turn_count or self.frame_hashes or self.runner:
            raise ValueError('Restore requires a fresh session')
        progress = restore(self, path)
        if self.window_memory:
            self.memory_flush_requested = False
            self.model_calls.setdefault('memory', 0)
        return progress

    def _buffer_frames(self, frames):
        pending = {f.id: f for f in [*frames, *self.pending_frames]}
        ordered = sorted(pending.values(), key=lambda f: f.video_time)
        for skipped in ordered[: -self.config.input_buffer_frames]:
            self.trace.emit(
                "frame_skipped",
                reason="input_buffer_overflow",
                frame_id=skipped.id,
                video_time=skipped.video_time,
                retained_in_trace=True,
            )
        self.pending_frames = ordered[-self.config.input_buffer_frames :]

    def _execution_state(self, cutoff):
        tasks = [
            self._task_view(t)
            for t in self.instructions.values()
            if t["status"] not in {"cancelled", "completed"}
        ]
        sources = {t["source_input_id"] for t in tasks if t.get("source_input_id")}
        recent = set(list(self.inputs)[-8:])
        current_jobs = [j for j in self.jobs.values() if self._current(j)]
        live = {
            j["id"]
            for j in current_jobs
            if j["status"] in {"queued", "running", "ready"}
        }
        selected_jobs = live | {j["id"] for j in current_jobs[-40:]}
        return {
            "tasks": tasks,
            "terminal_tasks": [
                {
                    k: t[k]
                    for k in ("id", "revision", "status", "mode", "last_delivered")
                }
                for t in self.instructions.values()
                if t["status"] in {"cancelled", "completed"}
            ],
            "used_task_ids": list(self.instructions),
            "user_inputs": [
                {k: v for k, v in source.items() if k != "snapshot"}
                | {"processed": uid in self.handled_inputs}
                for uid, source in self.inputs.items()
                if source["video_time"] <= cutoff
                and (uid not in self.handled_inputs or uid in sources or uid in recent)
            ],
            "jobs": [
                self._job_view(j, cutoff=cutoff)
                for j in current_jobs
                if j["id"] in selected_jobs
            ],
        }

    def preprocess_audio(self, audio, cutoff):
        if self.closed or not math.isfinite(cutoff) or audio.end_time > cutoff:
            raise ValueError("Invalid/closed audio input")
        if not self.transcription:
            raise ValueError("Configure continuous transcription before sending audio")
        self.transcription.submit(audio)

    def _queue(self, reason, focus=None, *, external=False):
        if self.closed:
            return
        if reason == "tool_result" and self.instructions.get(focus, {}).get("status") in {
            "completed", "waiting_for_user"
        }:
            focus = None
        self.work_seq += 1
        if external:
            self.internal_turns = 0
        item = (reason, focus)
        if item not in self.reasons:
            self.reasons.append(item)
        if self.runner is None or self.runner.done():
            self.runner = asyncio.create_task(self._drive(), name=f"{self.id}:react")

    def _interrupt(self, reason):
        self.generation += 1
        if self.inflight and not self.inflight.done():
            self.inflight.cancel()
            self.trace.emit(
                "foreground_interrupted", reason=reason, generation=self.generation
            )

    def _asr_updated(self):
        if self.closed:
            return
        relevant = [
            t
            for t in self.instructions.values()
            if t["status"] == "active" and t.get("pending")
        ]
        for task in relevant:
            self._queue("transcript", task["id"], external=True)
        if not relevant:
            self._queue("transcript", external=True)

    async def submit(
        self,
        *,
        frame=None,
        frames=None,
        audio=None,
        text=None,
        request_id=None,
        candidates=None,
        video_time=None,
        flush_memory=False,
    ):
        if type(flush_memory) is not bool:
            raise ValueError("flush_memory must be boolean")
        if frame is not None and frames is not None:
            raise ValueError("Supply frame or frames, not both")
        batch = list(frames) if frames is not None else ([frame] if frame else [])
        if any(
            batch[i].video_time > batch[i + 1].video_time for i in range(len(batch) - 1)
        ):
            raise ValueError("Batch frames must be in video-time order")
        if len({f.id for f in batch}) != len(batch):
            raise ValueError("Duplicate frame IDs within batch")
        if candidates is not None:
            # Old replay files may carry parser suggestions. The foreground sees the
            # original trusted user message; a separate parser is no longer involved.
            if not text:
                raise ValueError("Candidate hints require the original user text")
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "frame": frame.to_dict() if frame else None,
                    "frames": (
                        [f.to_dict() for f in batch] if frames is not None else None
                    ),
                    "audio": audio.to_dict() if audio else None,
                    "text": text,
                    "video_time": video_time,
                    "flush_memory": flush_memory,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        async with self.lock:
            if self.closed:
                raise ValueError("Session is closed")
            if request_id in self.requests:
                if self.requests[request_id] != fingerprint:
                    raise ValueError("Request ID reused with different input")
                return self.state()
            timestamp = (
                video_time
                if video_time is not None
                else (
                    batch[-1].video_time
                    if batch
                    else audio.end_time
                    if audio
                    else self.video_time
                )
            )
            if (
                not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)
                or timestamp < self.video_time
            ):
                raise ValueError("Video time must be finite, nonnegative and monotonic")
            if (
                any(f.video_time > timestamp for f in batch)
                or audio
                and audio.end_time > timestamp
            ):
                raise ValueError("Input exceeds the observation cutoff")
            if text is not None and (
                not isinstance(text, str) or not text.strip() or len(text) > 16000
            ):
                raise ValueError("User text must contain 1..16000 characters")
            if (
                text
                and len(set(self.inputs) - self.handled_inputs)
                >= self.config.max_pending_inputs
            ):
                raise ValueError(
                    "User input queue is full; retry without dropping the input"
                )
            for item in batch:
                if item.id in self.frame_hashes and self.frame_hashes[item.id] != (
                    item.video_time,
                    item.sha256,
                ):
                    raise ValueError("Frame ID reused with different content/time")
            batch = [f for f in batch if f.id not in self.frame_hashes]
            if audio and audio.id in self.audio_hashes:
                if self.audio_hashes[audio.id] != (
                    audio.start_time,
                    audio.end_time,
                    audio.sha256,
                ):
                    raise ValueError("Audio ID reused with different content/time")
                audio = None
            if audio:
                self.preprocess_audio(audio, timestamp)
            self.video_time = timestamp
            for frame in batch:
                self.capture_clock.capture(frame)
                self.frame_hashes[frame.id] = (frame.video_time, frame.sha256)
                self.trace.emit(
                    "frame_observed", frame=frame.to_dict(), video_time=timestamp
                )
            self._buffer_frames(batch)
            if audio:
                self.audio_hashes[audio.id] = (
                    audio.start_time,
                    audio.end_time,
                    audio.sha256,
                )
                self.trace.emit(
                    "audio_observed", audio=audio.to_dict(), video_time=timestamp
                )
            if text:
                uid = f"u{len(self.inputs) + 1}"
                self.inputs[uid] = {
                    "id": uid,
                    "text": text,
                    "video_time": timestamp,
                    "snapshot": self._capture(timestamp),
                }
                self.dialogue.append(
                    {"role": "user", "id": uid, "text": text, "video_time": timestamp}
                )
                self.trace.emit(
                    "user_input",
                    input_id=uid,
                    text=text,
                    request_id=request_id,
                    video_time=timestamp,
                )
                self._interrupt("user_steering")
            if request_id:
                self.requests[request_id] = fingerprint
            self.memory_flush_requested |= bool(
                flush_memory
                and self.hierarchy
                and not self.window_memory
                and (batch or self.pending_frames or self.memory_schedule.pending)
            )
            self._queue(
                "user" if text else "frame" if batch else "audio" if audio else "tick",
                external=True,
            )
            waiter = asyncio.get_running_loop().create_future()
            self.waiters.append((self.work_seq, waiter))
        await asyncio.shield(waiter)
        return self.state()

    def _resolve(self, through):
        remaining = []
        for seq, future in self.waiters:
            if seq <= through:
                if not future.done():
                    future.set_result(None)
            else:
                remaining.append((seq, future))
        self.waiters = remaining

    def _pending(self, task, snapshot):
        return {
            "id": f"ev-{task['id']}-{task['revision']}-{self.turn_count}",
            "video_time": snapshot["video_time"],
            "snapshot": copy.deepcopy(snapshot),
        }

    def _build(self, reason, focus):
        task = self.instructions.get(focus)
        pending = task.get("pending") if task and task["status"] == "active" else None
        snap = (
            copy.deepcopy(pending["snapshot"])
            if pending
            else self._capture(self.video_time)
        )
        cutoff = snap["video_time"]
        if reason == "memory_flush":
            # Finish the old context before introducing the next camera batch.
            cutoff = max(f["video_time"] for f in self.memory_schedule.pending.values())
            snap = {"video_time": cutoff, "frames": [], "history": self.prompt}
            pending = None
        history = (
            pending["snapshot"]["history"]
            if pending and cutoff < self.video_time
            else self.prompt
        )
        frames = {
            f["id"]: f for f in snap["frames"] if f["id"] not in history.frame_ids()
        }
        if self.window_memory and history is self.prompt and not pending:
            camera = sorted((f for f in frames.values() if f['id'] in self.frame_hashes
                and f['id'] not in self.memory_schedule.seen and not f.get('source_frame_id')),
                key=lambda f: f['video_time'])
            room = self.config.context_frame_budget - len(self.memory_schedule.pending)
            if len(camera) > room:
                if room <= 0:
                    raise ValueError('A full camera window must be reviewed before admitting more frames')
                cutoff = camera[room - 1]['video_time']
                snap['video_time'] = cutoff
                frames = {fid: f for fid, f in frames.items() if f['video_time'] <= cutoff}
                self._queue(reason, focus)
        retrieved = {}
        result_ids = []
        for job in self.jobs.values():
            if (
                job["status"] == "completed"
                and job["video_time"] <= cutoff
                and self._current(job)
                and job["id"] not in history.consumed_results
            ):
                result_ids.append(job["id"])
                for f in job.get("result", {}).get("frames", []):
                    if f["video_time"] <= cutoff:
                        retrieved[f["id"]] = f
        # Aggregate simultaneous tool results without letting their combined
        # images overflow a turn. References survive so the model can inspect
        # any deferred evidence explicitly in a later ReAct iteration.
        if self.window_memory:
            historical_reads = self._extra_image_ids(history)
            remaining = max(0, min(self.config.extra_image_budget - len(historical_reads),
                self._context_capacity() - len(history.frame_ids()) - len(frames)))
        else:
            remaining = max(0, self.config.context_frame_budget - len(frames))
        new_evidence = {
            fid: f
            for fid, f in retrieved.items()
            if fid not in history.frame_ids() and fid not in frames
        }
        if reason != "memory_flush":
            frames.update(dict(list(new_evidence.items())[:remaining]))
        selected = sorted(
            frames.values(),
            key=lambda f: f["video_time"],
        )
        evidence, audio_status = self._audio(cutoff)
        data = {
            "focus_task_id": focus if pending else None,
            "observation_cutoff": cutoff,
            "enabled_tools": self.model_settings["enabled_tools"],
            **self._execution_state(cutoff),
            "audio_evidence": evidence,
            "audio_input": audio_status,
        }
        if (
            self.capture_clock.enabled
            and self.capture_clock.inject
            and self.capture_clock.origin is not None
        ):
            pairs = [
                (self.frame_hashes[fid][0], at)
                for fid, at in self.capture_clock.frames.items()
                if fid in self.frame_hashes and self.frame_hashes[fid][0] <= cutoff
            ]
            at = max(pairs)[1] + cutoff - max(pairs)[0] if pairs else self.capture_clock.origin + cutoff
            data["real_time"] = {
                "capture_time": iso(at, self.capture_clock.zone),
                "timezone": self.capture_clock.zone,
                "source": self.capture_clock.source,
            }
        snap.update(
            frames=selected,
            history=history,
            result_ids=result_ids,
            audio_evidence=evidence,
            audio_input=audio_status,
        )
        return data, snap, history

    async def _model_call(self, method, messages, turn_id):
        messages = [copy.deepcopy(self.system_settings), *messages]
        kind = "compaction" if method == "compact" else "foreground"
        self.model_calls[kind] += 1
        self.trace.emit(f"{kind}_request", turn_id=turn_id, messages=messages)
        started = time.monotonic()
        token = WIRE_CONTEXT.set((self.trace, {"turn_id": turn_id, "module": kind}))
        try:
            self.inflight = asyncio.create_task(
                getattr(self.foreground, method)(messages)
            )
            result = await asyncio.wait_for(self.inflight, self.config.model_timeout)
        finally:
            WIRE_CONTEXT.reset(token)
        self.trace.emit(
            f"{kind}_raw",
            turn_id=turn_id,
            response=result,
            elapsed_ms=(time.monotonic() - started) * 1000,
        )
        return validate(
            result,
            compact=method == "compact",
            defer_tool_arguments=method != "compact",
            require_memory=(False if self.window_memory and method != 'compact' else self.hierarchy),
            window_memory=self.window_memory,
            activity_memory=self.activity_memory,
        )

    async def _review_memory_window(self):
        """Write one complete window independently of foreground actions/retries."""
        from .window_memory import review_request, validate_review
        async with self.lock:
            if self.closed or len(self.memory_schedule.pending) < self.config.context_frame_budget:
                return
            frames = sorted(self.memory_schedule.pending.values(),
                key=lambda f: (f['video_time'], f['id']))[:self.config.context_frame_budget]
            history = self.prompt
            if not history.turns:
                raise ValueError('A complete camera window must retain its observed context')
            cutoff = max(turn['cutoff'] for turn in history.turns)
            request = {'from_frame': frames[0]['id'], 'through_frame': frames[-1]['id']}
            state = self.workers.memory_write_state(self.id, cutoff)
            observation = observation_message({'time': cutoff, 'memory_update': request,
                'memory_state': state, 'memory_request': review_request()})
            messages = [*copy.deepcopy(history.messages()), observation]
            snapshot = {'frames': list(history.frames().values()), 'memory_review_frames': frames,
                'new_camera_frames': [], 'video_time': cutoff, 'window_memory': True,
                'memory_context_retired': True, 'memory_update': request,
                'memory_refs': [], 'known_tool_results': [],
                'memory_image_budget': self._tool_image_budget()}
            turn_id = f"m{self.model_calls['memory'] + 1}"
            operation_id = hashlib.sha256(
                f"{self.id}:window:{frames[0]['id']}:{frames[-1]['id']}:{cutoff}".encode()).hexdigest()[:32]
        pending = messages
        failure = None
        committed = None
        for attempt in range(self.config.max_attempts):
            output = None
            try:
                self.model_calls['memory'] += 1
                wire_messages = [copy.deepcopy(self.system_settings), *pending]
                self.trace.emit('memory_request', turn_id=turn_id, attempt=attempt + 1,
                    messages=wire_messages, video_time=cutoff,
                    reviewed_frame_ids=[f['id'] for f in frames])
                started = time.monotonic()
                token = WIRE_CONTEXT.set((self.trace, {'turn_id': turn_id, 'module': 'memory'}))
                try:
                    # User steering can interrupt foreground work without discarding
                    # this frozen, task-independent record-writing request.
                    output = await asyncio.wait_for(self.foreground.memorize(wire_messages),
                        self.config.model_timeout)
                finally:
                    WIRE_CONTEXT.reset(token)
                output = validate_review(output)
                self.trace.emit('memory_raw', turn_id=turn_id, response=output,
                    elapsed_ms=(time.monotonic() - started) * 1000)
                async with self.lock:
                    committed = self.workers.commit_memory_window(self.id, output['memory'],
                        snapshot, operation_id, self.capture_clock.frames)
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure = exc
                self.trace.emit('memory_protocol_error', turn_id=turn_id, attempt=attempt + 1,
                    error=f'{type(exc).__name__}: {exc}', errors=getattr(exc, 'issues', []),
                    foreground_actions_unchanged=True)
                pending = [*messages, observation_message({'protocol_error': str(exc),
                    'protocol_errors': getattr(exc, 'issues', []),
                    'rejected_output': output if output is not None else getattr(exc, 'rejected_output', None),
                    'instruction': 'Return the complete corrected memory JSON only. Keep the existing activity/interaction/entity schema. Do not answer users, operate tasks, call tools or repeat foreground actions.'})]
        async with self.lock:
            plan = {'due': True, 'new': [], 'frames': frames, 'request': request}
            if committed is None:
                self.workers.archive_memory_frames(self.id, frames, cutoff, self.capture_clock.frames)
                self.memory_schedule.skip(plan)
                self.trace.emit('memory_window_failed', turn_id=turn_id, video_time=cutoff,
                    raw_frames_archived=True, semantic_coverage=False, actions_committed=True,
                    retired_frame_ids=[f['id'] for f in frames],
                    reason='independent_memory_update_failed', error=str(failure))
            else:
                self.memory_schedule.accept(plan)
                self.trace.emit('memory_turn_committed', turn_id=turn_id, video_time=cutoff,
                    new_camera_frame_ids=[], reviewed_camera_frame_ids=[f['id'] for f in frames],
                    memory_update=request, coverage_complete=True, records=committed,
                    independent_call=True)
                self._queue_memory_index(snapshot, operation_id, turn_id)
            before_frames = len(history.frame_ids())
            checkpoint = history.commit_rotation()
            self.memory_flush_requested = False
            self.trace.emit('context_rotated', turn_id=turn_id, model_calls=0,
                trigger='independent_memory_update', scope='full_context',
                frame_budget=self.config.context_frame_budget, before_frames=before_frames,
                reviewed_camera_frames=len(frames), after_frames=0,
                previous_cutoff=checkpoint['cutoff'], memory_published_through=checkpoint['cutoff'],
                semantic_coverage=committed is not None)
            for task in self.instructions.values():
                event = task.get('pending')
                if event and event['video_time'] == cutoff:
                    event['snapshot']['history'] = history.fork(cutoff)
                    event['snapshot']['frames'] = []
            # Future queued requests must not reintroduce the retired window.
            for uid, source in self.inputs.items():
                if uid not in self.handled_inputs and source['video_time'] >= cutoff:
                    source['snapshot'] = self._capture(source['video_time'])
            self._checkpoint()

    def _queue_memory_index(self, snapshot, operation_id, turn_id):
        """Use the existing asynchronous text-embedding/indexing path."""
        self.tool_count += 1
        jid = f'tool_{self.tool_count}'
        while jid in self.jobs:
            self.tool_count += 1
            jid = f'tool_{self.tool_count}'
        job = {'id': jid, 'kind': 'memory_index', 'status': 'queued', 'task_id': None,
            'revision': None, 'identity': operation_id, 'arguments': {'window_id': operation_id},
            'depends_on': [], 'video_time': snapshot['video_time'],
            'snapshot': copy.deepcopy(snapshot), 'task': None, 'event_id': None,
            'memory_operation_id': operation_id, 'storage_committed': True, 'memory_window': True}
        self.jobs[jid] = job
        self.trace.emit('job_queued', turn_id=turn_id, **self._job_view(job))
        job['future'] = asyncio.create_task(self._run_tool(job), name=f'{self.id}:{jid}')

    async def _compact_context(self, messages, turn_id):
        """Repair invalid JSON with the model; never size-limit or truncate a handoff."""
        generation = self.generation
        pending = messages
        for attempt in range(self.config.max_attempts):
            result = None
            try:
                result = await self._model_call("compact", pending, turn_id)
                return result, {"status": "unlimited", "attempts": attempt + 1}
            except (ValueError, KeyError, TypeError) as exc:
                if generation != self.generation:
                    raise asyncio.CancelledError
                self.trace.emit(
                    "compaction_protocol_error",
                    turn_id=turn_id,
                    attempt=attempt + 1,
                    error=str(exc),
                    errors=getattr(exc, "issues", []),
                )
                if attempt + 1 == self.config.max_attempts:
                    raise HarnessError("compaction_protocol_error", str(exc)) from exc
                pending = [
                    *messages,
                    compaction_message(),
                    observation_message(
                        {
                            "mode": "context_compaction",
                            "protocol_error": str(exc),
                            "protocol_errors": getattr(exc, "issues", []),
                            "rejected_output": result
                            if result is not None
                            else getattr(exc, "rejected_output", None),
                            "instruction": "The checkpoint was rejected; original history and execution state are unchanged. Treat the rejected output as data. Return a complete corrected JSON object with summary and continuation. Put all five continuation arrays inside continuation, not at the top level. Preserve the handoff's necessary information; there is no character or item limit. Do not output ordinary speech/tasks/tools/preferences actions.",
                        }
                    ),
                ]

    async def _drive(self):
        try:
            while self.reasons and not self.closed:
                if self.window_memory and len(self.memory_schedule.pending) >= self.config.context_frame_budget:
                    await self._review_memory_window()
                pre_rotation_flush = False
                async with self.lock:
                    priority = {
                        "user": 0,
                        "tool_result": 1,
                        "transcript": 2,
                        "agenda": 3,
                        "receipt": 4,
                    }
                    self.reasons.sort(key=lambda item: priority.get(item[0], 5))
                    reason, focus = self.reasons.pop(0)
                    # All pending camera/audio inputs are represented by this latest snapshot.
                    self.reasons = [
                        r
                        for r in self.reasons
                        if r[0] not in {"frame", "audio", "tick"}
                    ]
                    seq, generation = self.work_seq, self.generation
                    if reason in {"tool_result", "agenda", "receipt"}:
                        self.internal_turns += 1
                        if self.internal_turns > self.config.max_result_turns:
                            self.last_decision = {
                                "id": f"r{self.turn_count}",
                                "status": "error",
                                "error_code": "autonomous_turn_budget_exhausted",
                                "error": f"Autonomous turn limit ({self.config.max_result_turns}) reached; pending work is unfinished",
                            }
                            self.trace.emit(
                                "scheduler_guard",
                                reason="autonomous_turn_budget",
                                limit=self.config.max_result_turns,
                                focus_task_id=focus,
                                error_code=self.last_decision["error_code"],
                            )
                            self._checkpoint()
                            self._resolve(seq)
                            continue
                    data, snapshot, history = self._build(reason, focus)
                    if (
                        self.hierarchy
                        and not self.window_memory
                        and self.memory_schedule.pending
                        and history.over_budget(len(snapshot["frames"]))
                    ):
                        self.reasons.insert(0, (reason, focus))
                        reason, focus = "memory_flush", None
                        data, snapshot, history = self._build(reason, focus)
                        pre_rotation_flush = True
                    input_ids = {f["id"] for f in snapshot["frames"]}
                    drained = [f for f in self.pending_frames if f.id in input_ids]
                    self.pending_frames = [
                        f for f in self.pending_frames if f.id not in input_ids
                    ]
                    self.turn_count += 1
                    turn_id = f"r{self.turn_count}"
                if reason in {"frame", "audio", "tick"}:
                    await asyncio.sleep(
                        max(
                            0,
                            self.last_observation_call
                            + self.config.observation_interval
                            - time.monotonic(),
                        )
                    )
                    self.last_observation_call = time.monotonic()
                try:
                    if generation != self.generation:
                        raise asyncio.CancelledError
                    # Fix the new input before compaction: removed historical images
                    # must not be reintroduced merely because they left the prefix.
                    fresh = snapshot["frames"]
                    if len(fresh) > self._context_capacity():
                        raise ValueError(
                            "Incoming images alone exceed context_frame_budget; "
                            "original history retained without compaction."
                        )
                    candidate = copy.deepcopy(history)
                    compaction = None
                    if self._context_over_budget(candidate, len(fresh)):
                        before = estimate_tokens(candidate.messages())
                        before_frames = len(candidate.frame_ids())
                        before_turns = len(candidate.turns)
                        if self.config.structured_handoff_enabled:
                            result, recovery = (
                                None,
                                {"status": "structured_handoff", "model_calls": 0},
                            )
                        else:
                            result, recovery = await self._compact_context(
                                candidate.messages(), turn_id
                            )
                        async with self.lock:
                            if generation != self.generation:
                                raise asyncio.CancelledError
                            checkpoint = (
                                candidate.commit_rotation()
                                if self.config.structured_handoff_enabled
                                else candidate.commit_compaction(result)
                            )
                            compaction = {
                                "checkpoint": checkpoint,
                                "length_recovery": recovery,
                                "trigger": "frame_count_only",
                                "scope": "full_context",
                                "frame_budget": self.config.context_frame_budget,
                                "incoming_frames": len(fresh),
                                "before_frames": before_frames,
                                "after_frames": len(candidate.frame_ids()),
                                "before_turns": before_turns,
                                "after_turns": len(candidate.turns),
                                "before_estimated_tokens": before,
                                "after_estimated_tokens": estimate_tokens(
                                    candidate.messages()
                                ),
                            }
                    async with self.lock:
                        if generation != self.generation:
                            raise asyncio.CancelledError
                        # Tools and ASR keep running during compaction. Reattach their
                        # current state at the SAME evidence cutoff before continuation.
                        data.update(self._execution_state(snapshot["video_time"]))
                        if self.hierarchy:
                            if candidate.checkpoint and not candidate.turns and not self.window_memory:
                                data["memory_tree"] = self.workers.memory_catalog(
                                    self.id, candidate.checkpoint["cutoff"]
                                )
                            if self.window_memory and candidate.checkpoint and not candidate.turns:
                                data['activities'] = self.workers.activity_overview(
                                    self.id, candidate.checkpoint['cutoff']
                                )
                        evidence, audio_status = self._audio(snapshot["video_time"])
                        data.update(audio_evidence=evidence, audio_input=audio_status)
                        snapshot.update(
                            audio_evidence=evidence, audio_input=audio_status
                        )
                        visible = candidate.frames()
                        visible.update({f["id"]: f for f in fresh})
                        for fid, frame in visible.items():
                            frame.update(self.derived_frame_metadata.get(fid, {}))
                        if self._context_over_budget(candidate, len(fresh)):
                            raise ValueError(
                                "Context compaction did not fit the frame budget; original history retained. "
                                "Increase context_frame_budget or reduce incoming images."
                            )
                        if compaction:
                            history.replace_with(candidate)
                            if self.config.structured_handoff_enabled:
                                self.trace.emit(
                                    "context_rotated",
                                    turn_id=turn_id,
                                    model_calls=0,
                                    frame_budget=self.config.context_frame_budget,
                                    previous_cutoff=checkpoint["cutoff"],
                                    memory_published_through=checkpoint["cutoff"],
                                )
                            else:
                                self.trace.emit(
                                    "context_compacted", turn_id=turn_id, **compaction
                                )
                            self.trace.emit(
                                "context_resumed",
                                turn_id=turn_id,
                                observation_cutoff=snapshot["video_time"],
                                **self._execution_state(snapshot["video_time"]),
                                profile_memory=self.profiles.index(),
                                available_frame_ids=list(visible),
                            )
                        # Tools may operate on EVERY retained original image, not
                        # just the newly buffered input. Only fresh images are appended.
                        snapshot.update(
                            frames=list(visible.values()),
                            history=history,
                            context_checkpoint=copy.deepcopy(history.checkpoint),
                            window_memory=self.window_memory,
                            memory_image_budget=self._tool_image_budget(),
                            known_tool_results=[
                                {
                                    **result_metadata(j["result"]),
                                    "module": j["kind"],
                                    "job_id": j["id"],
                                }
                                for j in list(self.jobs.values())[-40:]
                                if j["status"] == "completed"
                                and j["kind"] != "answer"
                                and j["video_time"] <= snapshot["video_time"]
                                and self._current(j)
                            ][-8:],
                            new_camera_frames=[
                                f
                                for f in fresh
                                if f["id"] in self.frame_hashes
                                and not f.get("source_frame_id")
                            ],
                        )
                        if self.hierarchy:
                            # Freeze read visibility with this context, including
                            # task branches and queued asynchronous tool calls.
                            # Current-window writes are stored/indexed normally;
                            # only a committed full-context rotation publishes them.
                            if not self.window_memory:
                                snapshot["memory_read_cutoff"] = (history.checkpoint or {}).get("cutoff")
                            plan = self.memory_schedule.plan(
                                snapshot["new_camera_frames"],
                                snapshot["frames"],
                                snapshot["video_time"],
                                force=False if self.window_memory else pre_rotation_flush or self.memory_flush_requested,
                            )
                            if self.window_memory and history is not self.prompt:
                                # An older user task may reason over its frozen causal
                                # branch; it must never publish or retire the live window.
                                plan = {'due':False,'new':[],'frames':[],'request':None}
                            snapshot["memory_plan"] = plan
                            snapshot["memory_review_frames"] = plan["frames"]
                            snapshot['memory_context_retired']=bool(self.window_memory and plan['due'])
                            snapshot.pop('memory_update',None)
                            data["memory_update"] = False
                            if plan["due"]:
                                data["memory_update"] = snapshot["memory_update"] = (
                                    plan["request"]
                                )
                            if plan['due'] or self.window_memory and not candidate.turns:
                                data["memory_state"] = self.workers.memory_state(
                                    self.id, snapshot["video_time"]
                                )
                        for jid in snapshot["result_ids"]:
                            missing = [
                                f["id"]
                                for f in self.jobs[jid]
                                .get("result", {})
                                .get("frames", [])
                                if f["id"] not in visible
                            ]
                            if missing:
                                self.jobs[jid]["deferred_image_ids"] = list(
                                    dict.fromkeys(
                                        [
                                            *self.jobs[jid].get(
                                                "deferred_image_ids", []
                                            ),
                                            *missing,
                                        ]
                                    )
                                )
                        observed_state = collect_state(self, data)
                        delta = observation_delta(data, observed_state, history)
                        if self.hierarchy:
                            delta["new_frames"] = len(snapshot["new_camera_frames"])
                        refs = set(
                            ()
                            if delta.get("resume")
                            else history.known_state().get("memory_refs", ())
                        )
                        visible_memory_refs = set(
                            () if delta.get("resume") else history.known_state().get("visible_memory_refs", ())
                        )
                        for name in ("memory_state", "memory_tree", "activities"):
                            refs.update(memory_ids(delta.get(name, {})))
                        for row in delta.get("jobs", []):
                            job = observed_state["jobs"].get(row["id"], {})
                            if (
                                job.get("status") == "completed"
                                and job.get("kind") in MEMORY_TOOLS
                            ):
                                refs.update(memory_ids(row.get("result", {})))
                                if job.get("kind") in MEMORY_READ_TOOLS:
                                    visible_memory_refs.update(memory_ids(row.get("result", {})))
                        if not self.hierarchy:
                            # Preserve the legacy flat-memory reference contract,
                            # whose long receipts can be rendered as text previews.
                            refs = set().union(
                                *(
                                    memory_ids(j.get("result", {}))
                                    for j in self.jobs.values()
                                    if j["status"] == "completed"
                                    and j["kind"] in MEMORY_TOOLS
                                    and j["video_time"] <= snapshot["video_time"]
                                )
                            )
                        snapshot["memory_refs"] = sorted(refs)
                        observed_state["memory_refs"] = sorted(refs)
                        snapshot["memory_visible_observation_ids"] = sorted(visible_memory_refs)
                        observed_state["visible_memory_refs"] = sorted(visible_memory_refs)
                        if (
                            reason in {"tool_result", "agenda", "receipt"}
                            and self.config.max_result_turns - self.internal_turns <= 2
                        ):
                            delta["loop_budget"] = {
                                "remaining_turns_after_this": max(
                                    0,
                                    self.config.max_result_turns - self.internal_turns,
                                ),
                                "instruction": "Finish the pending request using available evidence. Avoid repeated searches/crops; do not start tools that need a further turn when no turns remain. Do not invent evidence; honor the requested response format.",
                            }
                    observation = observation_message(delta, fresh)
                    messages = [*history.messages(), observation]
                    for attempt in range(self.config.max_attempts):
                        output = None
                        record_error = None
                        try:
                            try:
                                output = await self._model_call("act", messages, turn_id)
                            except ContractError as exc:
                                independent = self._independent_actions(exc, None, data) if attempt + 1 == self.config.max_attempts else None
                                if independent is None:
                                    raise
                                output, record_error = independent, exc
                            async with self.lock:
                                if generation != self.generation:
                                    raise asyncio.CancelledError
                                try:
                                    action_data = {**data, 'memory_update':False} if record_error else data
                                    execution = bind_actions(self, output, action_data, snapshot)
                                    proposed = self._prepare(execution, snapshot, action_data)
                                    self._commit(execution, proposed, snapshot, data, turn_id, record_error=record_error)
                                except RecordUpdateError as exc:
                                    independent = self._independent_actions(exc, output, data) if attempt + 1 == self.config.max_attempts else None
                                    if independent is None:
                                        raise
                                    output, record_error = independent, exc
                                    action_data = {**data, 'memory_update':False}
                                    execution = bind_actions(self, output, action_data, snapshot)
                                    proposed = self._prepare(execution, snapshot, action_data)
                                    self._commit(execution, proposed, snapshot, data, turn_id, record_error=record_error)
                                history.append(
                                    observation,
                                    output,
                                    snapshot["video_time"],
                                    [f["id"] for f in fresh],
                                    result_ids=snapshot["result_ids"],
                                    knowledge=remember_actions(
                                        observed_state,
                                        execution,
                                        self,
                                    ),
                                )
                                if self.window_memory and data.get('memory_update'):
                                    before_frames = len(history.frame_ids())
                                    checkpoint = history.commit_rotation()
                                    if record_error:
                                        self.trace.emit('memory_window_failed',turn_id=turn_id,
                                            video_time=snapshot['video_time'],raw_frames_archived=True,
                                            semantic_coverage=False,actions_committed=True,
                                            retired_frame_ids=[f['id'] for f in snapshot['memory_review_frames']],
                                            reason='record_update_rejected_independent_actions_committed',error=str(record_error))
                                    else:
                                        self.trace.emit('context_rotated', turn_id=turn_id, model_calls=0,
                                            trigger='memory_window_committed', scope='full_context',
                                            frame_budget=self.config.context_frame_budget, before_frames=before_frames,
                                            after_frames=0, previous_cutoff=checkpoint['cutoff'],
                                            memory_published_through=checkpoint['cutoff'])
                                for task in self.instructions.values():
                                    pending = task.get("pending")
                                    if (
                                        pending
                                        and pending["video_time"]
                                        == snapshot["video_time"]
                                    ):
                                        pending["snapshot"]["history"] = history.fork(
                                            snapshot["video_time"]
                                        )
                                        pending["snapshot"]["frames"] = []
                                for uid in self.handled_inputs:
                                    self.inputs[uid].pop("snapshot", None)
                                self.last_decision = {
                                    "id": turn_id,
                                    "status": "partial" if record_error else "ok",
                                    "controller": "single_foreground_react",
                                    "output": output,
                                }
                                if record_error:
                                    self.last_decision.update(record_update_status='rejected_after_retries',
                                        record_update_error=str(record_error),independent_actions_committed=True)
                                    self.trace.emit('protocol_error',turn_id=turn_id,attempt=attempt+1,
                                        error=str(record_error),errors=getattr(record_error,'issues',[]),
                                        independent_actions_committed=True)
                                    self.trace.emit('foreground_partial_commit',turn_id=turn_id,
                                        video_time=snapshot['video_time'],record_update_committed=False,
                                        independent_actions_committed=True,error=str(record_error))
                                if not pre_rotation_flush:
                                    self._resolve(seq)
                                self._checkpoint()
                            break
                        except (ValueError, KeyError, TypeError) as exc:
                            self.trace.emit(
                                "protocol_error",
                                turn_id=turn_id,
                                attempt=attempt + 1,
                                error=str(exc),
                                errors=getattr(exc, "issues", []),
                            )
                            if attempt + 1 == self.config.max_attempts:
                                if not self.config.skip_invalid_turns:
                                    raise
                                async with self.lock:
                                    if generation != self.generation:
                                        raise asyncio.CancelledError
                                    self._skip_protocol_turn(
                                        exc, observation, observed_state, snapshot,
                                        history, fresh, turn_id, reason, attempt + 1,
                                    )
                                    if not pre_rotation_flush:
                                        self._resolve(seq)
                                    self._checkpoint()
                                break
                            messages = [
                                *history.messages(),
                                observation,
                                observation_message(
                                    repair_feedback(
                                        exc,
                                        (
                                            output
                                            if output is not None
                                            else getattr(exc, "rejected_output", None)
                                        ),
                                        state=task_repair_state(
                                            self.instructions.values(),
                                            [
                                                j
                                                for j in self.jobs.values()
                                                if self._current(j)
                                            ],
                                            cutoff=snapshot["video_time"],
                                            new_user_input_ids=[
                                                u["id"]
                                                for u in data["user_inputs"]
                                                if not u["processed"]
                                            ],
                                            focus=data.get("focus_task_id"),
                                        ),
                                        hierarchy=self.hierarchy,
                                        activity_memory=self.activity_memory,
                                        window_memory=self.window_memory,
                                        memory_requested=bool(data.get('memory_update')),
                                    )
                                ),
                            ]
                    if self.window_memory and history is self.prompt:
                        await self._review_memory_window()
                except asyncio.CancelledError:
                    if self.closed:
                        break
                    async with self.lock:
                        self._buffer_frames(drained)
                    self.trace.emit(
                        "foreground_discarded",
                        turn_id=turn_id,
                        reason="superseded_generation",
                    )
                except Exception as exc:
                    async with self.lock:
                        self._buffer_frames(drained)
                        self.last_decision = {
                            "id": turn_id,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "error_code": getattr(exc, "code", "foreground_error"),
                        }
                        self.trace.emit(
                            "foreground_error",
                            turn_id=turn_id,
                            error=self.last_decision["error"],
                            error_code=self.last_decision["error_code"],
                        )
                        self._resolve(seq)
                        self._checkpoint()
                    if pre_rotation_flush:
                        # Preserve pending frames; do not repeatedly retry a failed
                        # forced update or rotate away its uncommitted evidence.
                        break
        except Exception as exc:
            self.last_decision = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            self.trace.emit("scheduler_error", error=self.last_decision["error"])
            self._resolve(self.work_seq)
        finally:
            if self.closed:
                self._resolve(self.work_seq)

    def skip_report(self):
        return {
            "skipped_turn_count": len(self.skipped_turns),
            "skipped_turns": copy.deepcopy(self.skipped_turns),
        }

    def _independent_actions(self,error,output,data):
        """Salvage only complete, explicit actions after a requested-record failure.

        Identity, authorization, task lifecycle, tool and reply checks still run
        normally. No JSON repair, guessed fields or rejected record labels.
        """
        if not self.config.skip_invalid_turns or not self.window_memory or not isinstance(data.get('memory_update'),dict):
            return None
        if isinstance(error,ContractError):
            if not error.issues or not all(i.get('path','').split('.')[0]=='memory' for i in error.issues):
                return None
        elif not isinstance(error,RecordUpdateError):
            return None
        candidate=output if output is not None else getattr(error,'rejected_output',None)
        if not isinstance(candidate,dict):
            return None
        value=copy.deepcopy(dict(candidate));value.pop('memory',None)
        speech=value.get('speech','')
        # Legacy text-only envelopes are losslessly unwrapped by validation.
        if isinstance(speech,dict) and set(speech)=={'text'}:speech=speech['text']
        speaking=isinstance(speech,str) and bool(speech.strip())
        if not speaking and not any(value.get(k) for k in ['tasks','tools','preferences']):
            return None
        raw=getattr(candidate,'raw_text',None) or getattr(error,'raw_text',None)
        return AgentOutput(value,raw or json.dumps(candidate,ensure_ascii=False,sort_keys=True))

    def _skip_protocol_turn(
        self, error, observation, observed_state, snapshot, history, fresh,
        turn_id, reason, attempts,
    ):
        """Drop a rejected transaction, retain observations, then await new work.

        Store camera originals independently of semantic memory. No rejected
        labels, task changes, speech, preferences or tool calls are executed.
        In particular, an initial failure must not create a placeholder path.
        """
        frames = snapshot.get("memory_review_frames", [])
        if self.hierarchy:
            plan = snapshot["memory_plan"]
            frames = plan["frames"] if plan["due"] else plan["new"]
            self.workers.archive_memory_frames(
                self.id, frames, snapshot["video_time"], self.capture_clock.frames
            )
            if self.window_memory:
                # Invalid foreground actions do not discard camera evidence.
                if plan['due']:
                    self.memory_schedule.skip(plan)
                else:
                    self.memory_schedule.accept(plan)
            else:
                self.memory_schedule.skip(plan)
            if not self.memory_schedule.pending:
                self.memory_flush_requested = False
        record = {
            "turn_id": turn_id,
            "video_time": snapshot["video_time"],
            "reason": reason,
            "attempts": attempts,
            "error": f"{type(error).__name__}: {error}",
            "frame_ids": [f["id"] for f in fresh],
            "memory_frame_ids": [f["id"] for f in frames],
            "memory_time_range": [
                min(f["video_time"] for f in frames),
                max(f["video_time"] for f in frames),
            ] if frames else None,
            "actions_committed": False,
        }
        history.append_skipped(
            observation,
            {
                "turn_id": turn_id,
                "status": "skipped",
                "instruction": "The previous model output remained invalid after retries. No actions from that output were executed. Its input images remain visible. Continue from the next observation using the existing task and current state.",
            },
            snapshot["video_time"],
            [f["id"] for f in fresh],
            result_ids=snapshot["result_ids"],
            knowledge=observed_state,
        )
        self.skipped_turns.append(record)
        if self.window_memory and snapshot['memory_plan']['due']:
            history.commit_rotation()
            self.trace.emit('memory_window_failed',turn_id=turn_id,
                video_time=snapshot['video_time'],raw_frames_archived=True,
                semantic_coverage=False,retired_frame_ids=[f['id'] for f in frames],
                reason='invalid_after_retries',error=str(error))
        self.last_decision = {
            "id": turn_id, "status": "skipped", "error_code": "protocol_error",
            "error": record["error"], "attempts": attempts,
        }
        self.trace.emit("foreground_turn_skipped", **record)

    def _source(self, item, allowed):
        uid = item["source_input_id"]
        if uid not in allowed or uid not in self.inputs:
            raise ValueError(
                "Task/preference change must cite a NEW trusted user input"
            )
        source = self.inputs[uid]
        if (
            not item["source_quote"].strip()
            or item["source_quote"] not in source["text"]
        ):
            raise ValueError(
                "source_quote must be a verbatim span of trusted user input"
            )
        return source

    def _prepare(self, output, snapshot, data):
        # Only bind_actions may create this private execution representation.
        proposed = copy.deepcopy(self.instructions)
        cutoff = snapshot["video_time"]
        allowed = {u["id"] for u in data["user_inputs"] if not u["processed"]}
        changed = set()
        def task_source(op):
            if op.get("control_origin") == "assistant":
                return {"id": op.get("source_input_id"), "video_time": cutoff, "snapshot": snapshot}
            return self._source(op, allowed)

        for op in output["tasks"]:
            tid, name = op["task_id"], op["op"]
            if name == "add":
                if tid in proposed:
                    raise ValueError("Task ID already exists; update or resume it")
                source = task_source(op)
                kind, policy = MODES[op["mode"]]
                task = {
                    "id": tid,
                    "origin": op["control_origin"],
                    "last_control_origin": op["control_origin"],
                    "text": op["text"],
                    "source_text": op["source_text"],
                    "source_input_id": source["id"],
                    "source_input_ids": op["source_input_ids"],
                    "goal_source_text": op["source_text"],
                    "goal_source_input_ids": list(op["source_input_ids"]),
                    "kind": kind,
                    "policy": policy,
                    "mode": op["mode"],
                    "revision": 1,
                    "status": "active",
                    "created_at": source["video_time"],
                    "pending": None,
                    "last_delivered": None,
                }
                if op["mode"] == "choice":
                    task["options"] = copy.deepcopy(op["options"])
                if kind == "question":
                    task["pending"] = self._pending(task, source["snapshot"])
                proposed[tid] = task
                changed.add(tid)
                continue
            task = proposed.get(tid)
            if not task or task["status"] in {"cancelled", "completed"}:
                raise ValueError(f"Task {tid} is unknown or already ended")
            if task["revision"] != op["revision"]:
                raise ValueError(
                    "Task changed after action binding; retry against current execution state"
                )
            if name in {"focus", "terminate", "wait_for_user"}:
                if task["status"] != "active":
                    raise ValueError(f"Task {tid} must be active before {name}")
                continue
            if name == "note":
                task.setdefault("work_notes", []).append(
                    {
                        "text": op["text"],
                        "video_time": cutoff,
                        "revision": task["revision"],
                    }
                )
                continue
            source = task_source(op)
            task["revision"] += 1
            task["last_control_origin"] = op["control_origin"]
            task["pending"] = None
            task["source_text"], task["source_input_id"] = (
                op["source_text"],
                source["id"],
            )
            task["source_input_ids"] = op["source_input_ids"]
            if name == "update":
                task.update(
                    text=op["text"],
                    mode=op["mode"],
                    kind=MODES[op["mode"]][0],
                    policy=MODES[op["mode"]][1],
                    status="active",
                    goal_source_text=op["source_text"],
                    goal_source_input_ids=list(op["source_input_ids"]),
                )
                if op["mode"] == "choice":
                    task["options"] = copy.deepcopy(op["options"])
                else:
                    task.pop("options", None)
            elif name == "cancel":
                task["status"] = "cancelled"
            elif name == "pause":
                task["status"] = "paused"
            else:
                if task["status"] not in {
                    "paused",
                    "waiting_for_user",
                }:
                    raise ValueError("Resume requires a paused or waiting task")
                task.update(status="active")
            if task["status"] == "active" and task["kind"] == "question":
                task["pending"] = self._pending(task, source["snapshot"])
            changed.add(tid)
        if (
            sum(
                t["status"] not in {"cancelled", "completed"} for t in proposed.values()
            )
            > self.config.max_active_tasks
        ):
            raise ValueError("Active task capacity exceeded")
        for preference in output["preferences"]:
            self._source(preference, allowed)
        if len({p["key"] for p in output["preferences"]}) != len(output["preferences"]):
            raise ValueError("Only one preference operation per key per transaction")
        self.profiles.validate_changes(output["preferences"])
        # The model chooses whether an active standing task needs a reply or
        # evidence. Create its causal work snapshot automatically; completed
        # interventions never leave a separate permission flag behind.
        event_targets = set(output["_speech_tasks"]) if output["speech"].strip() else set()
        event_targets.update(
            call["task_id"] for call in output["tools"]
            if call["task_id"] and call["name"] in TASK_TOOLS
        )
        for tid in event_targets:
            task = proposed.get(tid)
            if task and task["status"] == "active" and task["kind"] != "question" and (
                not task["pending"] or task["pending"]["video_time"] < cutoff
            ):
                task["pending"] = self._pending(task, snapshot)
        tools, argument_errors = [], {}
        for index, call in enumerate(output["tools"]):
            if call.get('_memory_window'):
                try:
                    self.workers.memory.window_segments(self.id,call['arguments']['records'],
                        snapshot['frames'],snapshot['memory_review_frames'],cutoff)
                except (ValueError,KeyError,TypeError) as exc:
                    raise RecordUpdateError(str(exc)) from exc
                tools.append(call)
                continue
            if call["name"] not in data["enabled_tools"] and not (
                self.hierarchy and "_memory_record" in call
            ):
                raise ValueError(f"Tool {call['name']} is disabled for this run")
            task = proposed.get(call["task_id"])
            if call["task_id"] and (not task or task["status"] != "active"):
                raise ValueError("Tool targets an inactive/unknown task")
            if call["name"] in TASK_TOOLS and task is not None:
                if not task["pending"]:
                    raise ValueError(
                        f"Task {task['id']} has no current work to continue. Use an active task at its evidence cutoff."
                    )
                if task["pending"]["video_time"] != cutoff:
                    raise ValueError(
                        f"Task {task['id']} tool cutoff is {task['pending']['video_time']}, but this turn is {cutoff}; wait for its focused turn."
                    )
            issues = tool_argument_issues(
                {**call, "name": "memory_record"} if "_memory_record" in call else call,
                call.get("_tool_index", call.get("_memory_record", index)),
                hierarchy=self.hierarchy,
                activity_memory=self.activity_memory,
            )
            if issues:
                if "_memory_record" in call:
                    raise ValueError(
                        f"Required memory[{call['_memory_record']}] is invalid: "
                        + describe_issues(issues)
                    )
                argument_errors[index] = issues
            if (
                not issues
                and call["name"] == "keyframe_write"
                and call["arguments"]["frame_id"]
                not in {f["id"] for f in snapshot["frames"]}
            ):
                raise ValueError(
                    "Keyframe must be an original image in the current context; "
                    "retrieve compressed images first"
                )
            if (
                not issues
                and call["name"] in MEMORY_TOOLS
                and hasattr(self.workers, "validate_memory_call")
            ):
                self.workers.validate_memory_call(
                    "memory_record" if "_memory_record" in call else call["name"],
                    self.id,
                    call["arguments"],
                    snapshot,
                )
            if not issues and call["name"] == "image_crop":
                visible_crop(snapshot["frames"], call["arguments"], cutoff)
            if not issues and call["name"] == "read_result":
                target = self.jobs.get(call["arguments"]["job_id"])
                if (
                    not target
                    or not self._current(target)
                    or target["video_time"] > cutoff
                    or "result" not in target
                ):
                    raise ValueError("Result unavailable at this evidence cutoff")
            if not set(call["depends_on"]) <= set(self.jobs):
                raise ValueError(
                    "Dependencies must reference harness IDs from existing jobs; "
                    "calls in the current output have not been assigned IDs yet"
                )
            tools.append(call)
        if (
            len(tools)
            + sum(j["status"] in {"queued", "running"} for j in self.jobs.values())
            > self.config.max_jobs
        ):
            raise ValueError("Tool queue capacity exceeded")
        speech = output["speech"]
        speaking = bool(speech.strip())
        transitions = set(output["_terminate"]) | set(output["_wait_for_user"])
        if speaking:
            for tid in output["_speech_tasks"]:
                task = proposed.get(tid)
                if not task or task["status"] != "active":
                    raise ValueError("Speech targets an inactive/unknown task")
                if task["pending"] and task["pending"]["video_time"] != cutoff:
                    raise ValueError(
                        f"Task {tid} pending cutoff is {task['pending']['video_time']}, but this turn is {cutoff}; wait for its focused turn before speaking."
                    )
        for tid in transitions:
            pending_delivery = any(
                self._current(j)
                and j["kind"] == "answer"
                and tid in j.get("task_revisions", {})
                and j["status"] == "ready"
                for j in self.jobs.values()
            )
            speaks_for_task = speaking and tid in output["_speech_tasks"]
            if pending_delivery and not speaks_for_task:
                raise ValueError(
                    "Settle this task's queued reply delivery before silently terminating/waiting. Other tasks, tools and transcription may continue independently."
                )
            if not speaks_for_task:
                proposed[tid].update(
                    status="completed"
                    if tid in output["_terminate"]
                    else "waiting_for_user",
                    pending=None,
                )
                changed.add(tid)
        handled = {
            uid
            for op in [*output["tasks"], *output["preferences"]]
            for uid in op.get("source_input_ids", [])
        }
        if speaking:
            handled.update(allowed)
        return proposed, changed, tools, handled, argument_errors

    def _commit(self, output, prepared, snapshot, data, turn_id, *, record_error=None):
        tasks, changed, tools, handled, argument_errors = prepared
        if self.hierarchy and data.get("memory_update") and record_error is None:
            records = []
            if self.window_memory:
                call = next(c for c in tools if c.get('_memory_window'))
                operation_id = hashlib.sha256(f'{self.id}:window:{turn_id}'.encode()).hexdigest()[:32]
                try:
                    committed = self.workers.commit_memory_window(self.id,call['arguments']['records'],
                        snapshot,operation_id,self.capture_clock.frames)
                except (ValueError,KeyError,TypeError) as exc:
                    raise RecordUpdateError(str(exc)) from exc
                call['_memory_operation_id'] = operation_id
                call['arguments'] = {'window_id':operation_id}
            for call in tools:
                if "_memory_record" in call:
                    operation_id = hashlib.sha256(
                        f"{self.id}:memory:{turn_id}:{call['_memory_record']}".encode()
                    ).hexdigest()[:32]
                    call["_memory_operation_id"] = operation_id
                    records.append((call["arguments"], operation_id))
            committed = committed if self.window_memory else self.workers.commit_memory(
                self.id,
                records,
                snapshot,
                self.capture_clock.frames,
                recorded_at=(self.capture_clock.origin + snapshot["video_time"])
                if self.capture_clock.enabled and self.capture_clock.origin is not None
                else None,
            )
            self.trace.emit(
                "memory_turn_committed",
                turn_id=turn_id,
                video_time=snapshot["video_time"],
                new_camera_frame_ids=[f["id"] for f in snapshot["new_camera_frames"]],
                reviewed_camera_frame_ids=[
                    f["id"] for f in snapshot["memory_review_frames"]
                ],
                memory_update=data["memory_update"],
                coverage_complete=True,
                records=committed,
            )
        if self.hierarchy:
            plan = snapshot["memory_plan"]
            if record_error is not None:
                self.workers.archive_memory_frames(self.id,plan['frames'],snapshot['video_time'],self.capture_clock.frames)
                self.memory_schedule.skip(plan)
            elif not plan["due"]:
                self.workers.archive_memory_frames(
                    self.id,
                    plan["new"],
                    snapshot["video_time"],
                    self.capture_clock.frames,
                )
                if plan["new"]:
                    self.trace.emit(
                        "memory_frames_pending",
                        turn_id=turn_id,
                        video_time=snapshot["video_time"],
                        frame_ids=[f["id"] for f in plan["new"]],
                    )
            if record_error is None:
                self.memory_schedule.accept(plan)
            if plan["due"] and not self.memory_schedule.pending:
                self.memory_flush_requested = False
        self.profiles.apply(output["preferences"], self.inputs, self.id)
        self.instructions = tasks
        self.handled_inputs.update(handled)
        if output["preferences"]:
            self.trace.emit(
                "profile_memory_changed",
                changes=output["preferences"],
                profile_id=self.profiles.profile_id,
            )
        if output["tasks"]:
            self.trace.emit(
                "instructions_committed",
                turn_id=turn_id,
                operations=output["tasks"],
                tasks=[self._task_view(t) for t in tasks.values()],
            )
        for job in self.jobs.values():
            if not self._current(job) and job["status"] in {
                "queued",
                "running",
                "ready",
            }:
                job["status"] = "stale"
                future = job.get("future")
                if future and not future.done():
                    future.cancel()
                self.trace.emit(
                    "job_stale", job_id=job["id"], reason="task_revision_changed"
                )
        for index, call in enumerate(tools):
            # Identity/task/reply validation precedes allocation. Bad arguments
            # get an explicit failed receipt; no worker or evidence write runs.
            self.tool_count += 1
            jid = f"tool_{self.tool_count}"
            while jid in self.jobs:
                self.tool_count += 1
                jid = f"tool_{self.tool_count}"
            task = tasks.get(call["task_id"])
            revision = task["revision"] if task else None
            event_id = task["pending"]["id"] if task and task["pending"] else None
            identity = json.dumps(
                {**call, "id": jid, "revision": revision, "event_id": event_id},
                sort_keys=True,
            )
            job = {
                "id": jid,
                "kind": call["name"],
                "status": "queued",
                "task_id": call["task_id"],
                "revision": revision,
                "identity": identity,
                "arguments": copy.deepcopy(call["arguments"]),
                "depends_on": copy.deepcopy(call["depends_on"]),
                "video_time": snapshot["video_time"],
                "snapshot": {
                    k: copy.deepcopy(v) for k, v in snapshot.items() if k != "history"
                },
                "task": self._task_view(task, cutoff=snapshot["video_time"])
                if task
                else None,
                "event_id": event_id,
            }
            self.jobs[job["id"]] = job
            if "_memory_operation_id" in call:
                job["memory_operation_id"] = call["_memory_operation_id"]
                job["storage_committed"] = True
            if call.get('_memory_window'):
                job['memory_window'] = True
            if index in argument_errors:
                job.update(
                    status="failed",
                    error="Invalid tool arguments:\n"
                    + describe_issues(argument_errors[index]),
                    error_details={
                        "code": "invalid_tool_arguments",
                        "issues": copy.deepcopy(argument_errors[index]),
                        "executed": False,
                        "instruction": "Correct every listed issue and submit a new call, or abandon this call if unnecessary. Other calls may already be running; do not repeat them.",
                    },
                )
                self.trace.emit(
                    "tool_argument_error",
                    turn_id=turn_id,
                    job_id=jid,
                    module=job["kind"],
                    error_details=job["error_details"],
                )
                focus = job["task_id"] or next(iter(output["_speech_tasks"]), None)
                self._queue("tool_result", focus)
                continue
            self.trace.emit("job_queued", turn_id=turn_id, **self._job_view(job))
            job["future"] = asyncio.create_task(
                self._run_tool(job), name=f"{self.id}:{job['id']}"
            )
        speech = output["speech"]
        if not speech.strip():
            self.trace.emit(
                "model_silent", turn_id=turn_id, video_time=snapshot["video_time"]
            )
        else:
            self.answer_count += 1
            jid = f"reply_{self.answer_count}"
            while jid in self.jobs:
                self.answer_count += 1
                jid = f"reply_{self.answer_count}"
            primary_task = (
                output["_speech_tasks"][0] if output["_speech_tasks"] else None
            )
            answer_sources = set()
            for tid in output["_speech_tasks"]:
                answer_sources.update(
                    tasks[tid].get("source_input_ids")
                    or ([tasks[tid]["source_input_id"]] if tasks[tid].get("source_input_id") else [])
                )
            if not output["_speech_tasks"]:
                answer_sources.update(handled)
            self.jobs[jid] = {
                "id": jid,
                "kind": "answer",
                "status": "ready",
                "task_id": primary_task,
                "source_input_ids": sorted(answer_sources),
                "task_revisions": {
                    tid: tasks[tid]["revision"] for tid in output["_speech_tasks"]
                },
                "event_ids": {
                    tid: (tasks[tid]["pending"] or {}).get("id")
                    for tid in output["_speech_tasks"]
                },
                "termination_task_ids": [tid for tid in output["_terminate"] if tid in output["_speech_tasks"]],
                "waiting_task_ids": [tid for tid in output["_wait_for_user"] if tid in output["_speech_tasks"]],
                "video_time": snapshot["video_time"],
                "result": {"text": speech},
            }
            self.trace.emit(
                "answer_ready",
                receipt_id=jid,
                task_id=primary_task,
                task_ids=output["_speech_tasks"],
                source_input_ids=sorted(answer_sources),
                termination_task_ids=list(self.jobs[jid]['termination_task_ids']),
                text=speech,
                video_time=snapshot["video_time"],
                turn_id=turn_id,
            )
        # Registering a question from an earlier queued input requires a separate
        # causal branch, not an answer made with the newest frame window.
        for tid in changed:
            task = tasks[tid]
            if (
                task["status"] == "active"
                and task["pending"]
                and task["pending"]["video_time"] != snapshot["video_time"]
            ):
                self._queue("agenda", tid)
        self._continue_idle_questions()
        if any(uid not in self.handled_inputs for uid in self.inputs) and handled:
            self._queue("user")
        if not speech.strip():
            for tid, task in self.instructions.items():
                pending = task.get("pending")
                if (
                    task["kind"] == "question"
                    or not pending
                    or pending["video_time"] != snapshot["video_time"]
                ):
                    continue
                if any(
                    j.get("task_id") == tid
                    and self._current(j)
                    and j["status"] in {"queued", "running", "ready"}
                    for j in self.jobs.values()
                ):
                    continue
                # A completed inspection that warrants silence must not pin a
                # continuous watch to an old cutoff through future compactions.
                task["pending"] = None
                self.trace.emit(
                    "task_event_retired",
                    task_id=tid,
                    event_id=pending["id"],
                    reason="silent_evaluation_complete",
                )

    def _continue_idle_questions(self):
        """One bounded nudge per unanswered event; never spin while work is running."""
        for tid, task in self.instructions.items():
            pending = task.get("pending")
            if task["kind"] != "question" or task["status"] != "active" or not pending:
                continue
            if any(j['kind']=='answer' and j['status']=='ready' and self._current(j)
                   and tid in j.get('task_revisions',{}) for j in self.jobs.values()):
                continue
            if pending["id"] in self.question_continuations:
                continue
            if any(
                j["status"] in {"queued", "running"}
                and not j.get('memory_window')
                and self._current(j)
                and (
                    j.get("task_id") == tid
                    or j.get("task_id") is None
                    and j["video_time"] == pending["video_time"]
                )
                for j in self.jobs.values()
            ):
                continue
            if self._audio(pending["video_time"])[1].get("pending"):
                continue
            if any(
                reason in {"tool_result", "transcript", "agenda"}
                and focus in {None, tid}
                for reason, focus in self.reasons
            ):
                continue
            self.question_continuations.add(pending["id"])
            self.trace.emit(
                "question_continuation_queued",
                task_id=tid,
                event_id=pending["id"],
                video_time=pending["video_time"],
                reason="pending_question_idle",
            )
            self._queue("agenda", tid)

    def _current(self, job):
        if self.closed:
            return False
        refs = job.get(
            "task_revisions",
            {job["task_id"]: job.get("revision")} if job.get("task_id") else {},
        )
        # Tool task references preserve context and explicit user steering.
        # Finishing/waiting on a task must not discard an independent tool.
        allowed_statuses = {"active"} if job["kind"] == "answer" else {
            "active", "completed", "waiting_for_user"
        }
        return all(
            tid in self.instructions
            and self.instructions[tid]["status"] in allowed_statuses
            and self.instructions[tid]["revision"] == revision
            for tid, revision in refs.items()
        )

    async def _run_tool(self, job):
        try:
            for dep in job["depends_on"]:
                dependency = self.jobs[dep]
                if dependency.get("future"):
                    await asyncio.shield(dependency["future"])
                if dependency["status"] != "completed":
                    raise ValueError(
                        f"Required tool {dep} did not complete successfully"
                    )
                if dependency["video_time"] > job["video_time"]:
                    raise ValueError("Dependency evidence exceeds the frozen cutoff")
            async with self.slots:
                async with self.lock:
                    if not self._current(job) or job["status"] != "queued":
                        job["status"] = "stale"
                        return
                    job["status"] = "running"
                    snap = job["snapshot"]
                    evidence, audio_status = self._audio(job["video_time"])
                    payload = {
                        k: copy.deepcopy(v) for k, v in snap.items() if k != "history"
                    }
                    payload.update(
                        session_id=self.id,
                        task=job["task"],
                        arguments=job["arguments"],
                        audio_evidence=evidence,
                        audio_input=audio_status,
                        results=copy.deepcopy(snap.get("known_tool_results", [])),
                        meta={
                            "id": job["id"],
                            "logical_id": job.get("memory_operation_id")
                            or hashlib.sha256(
                                f"{self.id}:{job['identity']}".encode()
                            ).hexdigest()[:32],
                            "task_id": job["task_id"],
                            "revision": job["revision"],
                            "trigger_id": job["event_id"],
                        },
                    )
                    self.trace.emit(
                        "worker_request",
                        job_id=job["id"],
                        module=job["kind"],
                        payload=payload,
                    )
                token = WIRE_CONTEXT.set(
                    (self.trace, {"job_id": job["id"], "module": job["kind"]})
                )
                try:
                    if job["kind"] == "image_crop":
                        result = {
                            "frames": [
                                visible_crop(
                                    payload["frames"],
                                    job["arguments"],
                                    job["video_time"],
                                )
                            ]
                        }
                    elif job["kind"] == "profile_search":
                        result = {
                            "entries": self.profiles.search(job["arguments"]["query"])
                        }
                    elif job["kind"] == "read_result":
                        args = job["arguments"]
                        target = self.jobs[args["job_id"]]
                        raw = json.dumps(
                            model_result(target['kind'], target["result"]),
                            ensure_ascii=False,
                        )
                        result = {
                            "job_id": args["job_id"],
                            "offset": args["offset"],
                            "text": raw[
                                args["offset"] : args["offset"] + args["limit"]
                            ],
                            "total_chars": len(raw),
                            "next_offset": min(
                                len(raw), args["offset"] + args["limit"]
                            ),
                        }
                    else:
                        result = await asyncio.wait_for(
                            self.workers.run(job["kind"], payload),
                            self.config.worker_timeout,
                        )
                finally:
                    WIRE_CONTEXT.reset(token)
                if not isinstance(result, dict):
                    raise ValueError("Tool must return an object")
                for item in result.get("frames", []):
                    ts = item.get("video_time")
                    if (
                        not isinstance(ts, (float, int))
                        or not math.isfinite(ts)
                        or not 0 <= ts <= job["video_time"]
                    ):
                        raise ValueError(
                            "Retrieved visual evidence exceeds the frozen cutoff"
                        )
                async with self.lock:
                    if not self._current(job) or job["status"] == "stale":
                        job["status"] = "stale"
                        self.trace.emit(
                            "job_stale", job_id=job["id"], reason="late_result"
                        )
                        return
                    job["result"], job["status"] = result, "completed"
                    for frame in result.get("frames", []):
                        if frame.get("source_frame_id"):
                            self.derived_frame_metadata[frame["id"]] = {
                                k: copy.deepcopy(frame[k])
                                for k in ("source_frame_id", "bbox_1000", "bbox_pixels")
                                if k in frame
                            }
                    self.trace.emit(
                        "worker_result",
                        job_id=job["id"],
                        module=job["kind"],
                        result=result,
                    )
                    if job["kind"] == "memory_index":
                        if not job.get('memory_window'):
                            self._continue_idle_questions()
                    elif job["kind"] != "keyframe_write" or "event" in job["arguments"]:
                        self._queue("tool_result", job["task_id"])
                    self._checkpoint()
        except asyncio.CancelledError:
            job["status"] = "stale" if job["status"] == "stale" else "cancelled"
            self.trace.emit("job_cancelled", job_id=job["id"], status=job["status"])
        except Exception as exc:
            async with self.lock:
                job["status"] = "failed" if self._current(job) else "stale"
                job["error"] = f"{type(exc).__name__}: {exc}"
                self.trace.emit(
                    "worker_error",
                    job_id=job["id"],
                    module=job["kind"],
                    error=job["error"],
                )
                if self._current(job):
                    self._queue("tool_result", job["task_id"])
                self._checkpoint()

    async def acknowledge(self, receipt_id, delivered=True):
        async with self.lock:
            if type(delivered) is not bool:
                raise ValueError("delivered must be boolean")
            job = self.jobs.get(receipt_id)
            if not job or job["kind"] != "answer":
                raise ValueError("Unknown reply receipt")
            if receipt_id in self.receipts:
                return self.state()
            if job["status"] != "ready" or not self._current(job):
                raise ValueError("Reply is no longer eligible for delivery")
            self._interrupt("delivery_state_changed")
            job["status"] = "delivered" if delivered else "failed"
            if delivered:
                self.receipts[receipt_id] = True
                job['delivery_index']=len(self.receipts)
                self.dialogue.append(
                    {
                        "role": "assistant",
                        "text": job["result"]["text"],
                        "task_ids": list(job["task_revisions"]),
                        "video_time": job["video_time"],
                    }
                )
                for tid in job["task_revisions"]:
                    task = self.instructions[tid]
                    task["last_delivered"] = self.video_time
                    if tid in job["termination_task_ids"]:
                        task.update(status="completed", pending=None)
                    elif tid in job["waiting_task_ids"]:
                        task.update(status="waiting_for_user", pending=None)
                    elif (
                        task["kind"] != "question"
                        and task["pending"]
                        and task["pending"]["id"] == job["event_ids"][tid]
                    ) and not any(
                        j.get("task_id") == tid
                        and self._current(j)
                        and j["status"] in {"queued", "running", "ready"}
                        for j in self.jobs.values()
                    ):
                        # Retire a completed intervention, not its ongoing task.
                        # Questions keep their event until an explicit task op.
                        if (
                            task["pending"]
                            and task["pending"]["id"] == job["event_ids"][tid]
                        ):
                            task["pending"] = None
                self.trace.emit(
                    "answer_delivered",
                    receipt_id=receipt_id,
                    task_ids=list(job["task_revisions"]),
                    source_input_ids=job.get("source_input_ids", []),
                    termination_task_ids=job.get('termination_task_ids',[]),
                    video_time=self.video_time,
                )
            else:
                job["error"] = "Delivery was not acknowledged"
                self.trace.emit("answer_undelivered", receipt_id=receipt_id)
                self._queue("receipt", job["task_id"], external=True)
            retained_reasons = []
            for reason, focus in self.reasons:
                status = self.instructions.get(focus, {}).get("status")
                if focus is not None and status != "active":
                    if reason == "tool_result" and status in {"completed", "waiting_for_user"}:
                        focus = None
                    else:
                        continue
                if (reason, focus) not in retained_reasons:
                    retained_reasons.append((reason, focus))
            self.reasons = retained_reasons
            for task in self.instructions.values():
                if (
                    task["status"] == "active"
                    and task["pending"]
                    and task["id"] not in job["task_revisions"]
                ):
                    self._queue("agenda", task["id"], external=True)
            # A receipt can interrupt a camera turn; make its already accepted input
            # visible again rather than leaving that caller waiting forever.
            if self.waiters or self.reasons:
                self._queue("receipt", external=True)
            self._continue_idle_questions()
            self._checkpoint()
            return self.state()

    async def cancel(self, task_id):
        async with self.lock:
            if task_id not in self.instructions:
                raise ValueError("Unknown task")
            task = self.instructions[task_id]
            if task["status"] == "cancelled":
                return
            task["status"], task["pending"] = "cancelled", None
            task["revision"] += 1
            self._interrupt("explicit_user_cancel")
            for job in self.jobs.values():
                if not self._current(job) and job["status"] in {
                    "queued",
                    "running",
                    "ready",
                }:
                    job["status"] = "stale"
                    if job.get("future") and not job["future"].done():
                        job["future"].cancel()
            self.trace.emit("user_cancel", task_id=task_id, revision=task["revision"])
            if self.waiters:
                self._queue("user", external=True)
            self._checkpoint()

    async def wait_idle(self, timeout=30):
        deadline = time.monotonic() + timeout
        while True:
            if any(
                j["kind"] == "answer" and j["status"] == "ready" and self._current(j)
                for j in self.jobs.values()
            ):
                return True
            pending = [
                j["future"]
                for j in self.jobs.values()
                if j.get("future") and not j["future"].done()
            ]
            pending += [
                f
                for f in (
                    self.runner,
                    self.transcription.runner if self.transcription else None,
                )
                if f and not f.done()
            ]
            if not pending:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )

    async def flush_memory(self):
        """Legacy compatibility; full-window mode never reviews a short tail."""
        if self.window_memory:
            return self.state()
        if self.hierarchy and (self.memory_schedule.pending or self.pending_frames):
            return await self.submit(video_time=self.video_time, flush_memory=True)
        return self.state()

    async def close(self):
        async with self.lock:
            if self.closed:
                return
            self.closed = True
            self._interrupt("session_closed")
            pending = [
                j["future"]
                for j in self.jobs.values()
                if j.get("future") and not j["future"].done()
            ]
            if self.runner and not self.runner.done():
                pending.append(self.runner)
            for future in pending:
                future.cancel()
            self._resolve(self.work_seq)
        await asyncio.gather(*pending, return_exceptions=True)
        if self.transcription:
            await self.transcription.close()
        self.trace.emit("session_closed", video_time=self.video_time)
        self._checkpoint()
        if self.owns_profiles:
            self.profiles.close()


class OnlineInbox:
    """Submit inputs concurrently; Session owns FIFO validation and one model loop."""

    def __init__(self, session):
        self.session, self.closed, self.pending = session, False, set()

    def enqueue(self, payload):
        if self.closed:
            raise ValueError("Inbox closed")

        async def submit():
            try:
                return {
                    "status": "processed",
                    "state": await self.session.submit(**payload),
                }
            except Exception as exc:
                self.session.trace.emit(
                    "input_error", error=f"{type(exc).__name__}: {exc}"
                )
                return {"status": "error", "error": str(exc)}

        future = asyncio.create_task(submit())
        self.pending.add(future)
        future.add_done_callback(self.pending.discard)
        return future

    async def close(self):
        self.closed = True
        pending = list(self.pending)
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

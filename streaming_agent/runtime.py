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
from collections import deque
from dataclasses import asdict
from pathlib import Path

from .agent_context import AgentConfig, PromptHistory, estimate_tokens
from .agent_protocol import PROTOCOL_VERSION, PROMPT_REVISION, ContractError, tool_argument_issues, validate
from .protocol_errors import describe_issues, repair_feedback
from .foreground import AgentOutput, compaction_message, observation_message
from .action_binding import bind_actions
from .consolidated_profile import validate_startup_tasks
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
RUNTIME_REVISION = PROMPT_REVISION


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
        if self.config.split_window_memory and not self.window_memory:
            raise ValueError("Split window memory requires activity memory on rotation")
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
        self.end_of_stream = False
        self.end_of_stream_done = False
        self.stream_finish_lock = asyncio.Lock()
        self.video_time = 0.0
        self.pending_frames, self.frame_hashes, self.audio_hashes = [], {}, {}
        from .rgb_filter import RGBFilterConfig, RGBFrameFilter
        self.rgb_filter = RGBFrameFilter(RGBFilterConfig.from_runtime(self.config))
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
        self.window_review = None
        self.window_archive = None
        self.window_archives = deque()
        self.window_busy = False
        self.window_idle = asyncio.Condition(self.lock)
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
        if self.config.rgb_filter_enabled:
            self.model_settings['features']['rgb_filter'] = True
        profile, registrations = self.profiles.session_bootstrap()
        if profile:
            self.model_settings["consolidated_profile"] = profile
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
        if registrations:
            validate_startup_tasks(registrations, self.config.max_active_tasks)
            source = {"id": None, "video_time": self.video_time, "snapshot": self._capture(self.video_time)}
            for task in registrations:
                op = {**task, "control_origin": "profile", "source_text": "", "source_input_ids": []}
                self.instructions[task["task_id"]] = self._new_task(op, source)
            self.trace.emit("profile_tasks_loaded", task_ids=list(self.instructions))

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
                "end_of_stream": self.end_of_stream,
                "end_of_stream_done": self.end_of_stream_done,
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
                "rgb_filter": self.rgb_filter.summary(),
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

    def _clock_observation(self, cutoff):
        clock = self.capture_clock
        if not (clock.enabled and clock.inject and clock.origin is not None):
            return None
        pairs = (
            (self.frame_hashes[fid][0], at)
            for fid, at in clock.frames.items()
            if fid in self.frame_hashes and self.frame_hashes[fid][0] <= cutoff
        )
        video_time, captured_at = max(pairs, default=(0, clock.origin))
        return {
            "capture_time": iso(captured_at + cutoff - video_time, clock.zone),
            "timezone": clock.zone,
            "source": clock.source,
        }

    def _context_capacity(self):
        # Retrieved originals/crops do not consume the camera-window cadence.
        return self.config.context_frame_budget + (
            self.config.extra_image_budget if self.window_memory else 0)

    def _tool_image_budget(self):
        return min(self.config.extra_image_budget, self._context_capacity())

    def _camera_frame_ids(self, history):
        # Frozen task branches may retain a camera window after the live
        # schedule has advanced. Classify against this branch's own boundary.
        retired = history.checkpoint['cutoff'] if history.checkpoint else float('-inf')
        camera = set()
        for turn in history.turns:
            if 'camera_frame_ids' in turn:
                camera.update(turn['camera_frame_ids'])
            else:
                camera.update(fid for fid in turn['frame_ids']
                              if fid in self.memory_schedule.pending
                              or fid in self.frame_hashes and self.frame_hashes[fid][0] > retired)
        return camera

    def _extra_image_ids(self, history):
        return history.frame_ids() - self._camera_frame_ids(history)

    def _context_over_budget(self, history, incoming=0):
        return not self.end_of_stream and len(history.frame_ids()) + incoming > self._context_capacity()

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
            from .window_memory import migrate_history

            self.memory_schedule.interval = None
            self.memory_flush_requested = False
            self.model_calls.setdefault('memory', 0)
            migrate_history(self.prompt)
            for state in [*self.inputs.values(), *(t.get('pending') or {} for t in self.instructions.values())]:
                if snapshot := state.get('snapshot'):
                    migrate_history(snapshot['history'])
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

    def _mark_end_of_stream(self):
        if self.end_of_stream:
            return
        self.end_of_stream = True
        self.memory_flush_requested = False
        if self.window_review is not None:
            self.window_review.cancel()
        self.window_idle.notify_all()

    def _queue(self, reason, focus=None, *, external=False):
        if self.closed:
            return
        # Tool completion/delivery updates state; only new input starts a new
        # foreground decision. Never drain a tool ReAct loop within one batch.
        if reason in {'tool_result', 'agenda', 'receipt'}:
            return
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
        end_of_stream=False,
    ):
        if type(end_of_stream) is not bool:
            raise ValueError("end_of_stream must be boolean")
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
                    "end_of_stream": end_of_stream,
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
            if self.end_of_stream and (batch or audio or text is not None or timestamp != self.video_time):
                raise ValueError("The stream has ended; only ticks at its final video time are allowed")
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
            if end_of_stream:
                self._mark_end_of_stream()
            if self.end_of_stream:
                self.end_of_stream_done = False
            self.video_time = timestamp
            for frame in batch:
                self.capture_clock.capture(frame)
                self.frame_hashes[frame.id] = (frame.video_time, frame.sha256)
                self.trace.emit(
                    "frame_observed", frame=frame.to_dict(), video_time=timestamp
                )
            if self.config.rgb_filter_enabled:
                visible = self.prompt.frame_ids() | {f.id for f in self.pending_frames}
                selected = []
                previous = self.rgb_filter.previous
                retired = (self.prompt.checkpoint or {}).get('cutoff', float('-inf'))
                if (text and not batch and previous and previous.id not in visible
                        and (not self.window_memory or previous.video_time > retired)):
                    promoted = self.rgb_filter.promote_previous()
                    if promoted:
                        selected.append(self.rgb_filter.previous)
                        visible.add(self.rgb_filter.previous.id)
                        self.trace.emit('rgb_frame_promoted', **promoted,
                                        original_retained_in_trace=True)
                for index, camera in enumerate(batch):
                    force = ('end_of_stream' if end_of_stream else 'user_input' if text else None
                             ) if index == len(batch)-1 else None
                    decision = self.rgb_filter.decide(camera, force_reason=force,
                        reference_available=self.rgb_filter.reference is None
                            or self.rgb_filter.reference.id in visible)
                    self.trace.emit('rgb_frame_selection', **decision,
                                    original_retained_in_trace=True)
                    if decision['keep']:
                        selected.append(camera)
                        visible.add(camera.id)
                batch = selected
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
                and not self.end_of_stream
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
        if self.window_memory and history is self.prompt:
            # Camera frames from a retired window only return via an explicit read.
            frames = {fid: f for fid, f in frames.items() if fid not in self.memory_schedule.seen}
        if self.window_memory and not self.end_of_stream and history is self.prompt and not pending:
            camera = sorted((f for f in frames.values() if f['id'] in self.frame_hashes
                and f['id'] not in self.memory_schedule.seen and not f.get('source_frame_id')),
                key=lambda f: f['video_time'])
            room = self.config.context_frame_budget - len(self._camera_frame_ids(history))
            if len(camera) > room:
                if room <= 0:
                    raise ValueError('A full camera window must be reviewed before admitting more frames')
                cutoff = camera[room - 1]['video_time']
                snap['video_time'] = cutoff
                overflow = {f['id'] for f in camera[room:]}
                frames = {fid: f for fid, f in frames.items()
                    if f['video_time'] <= cutoff and fid not in overflow}
                self._queue(reason, focus)
        camera_input_ids = set(frames)
        retrieved = {}
        result_ids = []
        for job in self.jobs.values():
            if (
                (job["status"] == "completed" or job["status"] == "failed" and job["kind"] in self.model_settings["enabled_tools"])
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
        # any deferred evidence explicitly in a later observation.
        if self.window_memory:
            historical_reads = self._extra_image_ids(history)
            remaining = max(0, min(self.config.extra_image_budget - len(historical_reads),
                self._context_capacity() - len(history.frame_ids()) - len(frames)))
        elif self.end_of_stream:
            remaining = max(0, self._context_capacity() - len(history.frame_ids()) - len(frames))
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
        decision = self.rgb_filter.last_decision
        if self.config.rgb_filter_enabled and decision and decision['video_time'] <= cutoff:
            data['visual_sampling'] = {'policy':decision['policy'],
                'latest_camera_time':decision['video_time'],
                'latest_camera_frame_added':decision['keep'],
                'last_retained_frame_id':self.rgb_filter.reference.id,
                'last_retained_frame_time':self.rgb_filter.reference.video_time}
        if clock := self._clock_observation(cutoff):
            data["real_time"] = clock
        snap.update(
            frames=selected,
            camera_input_ids=camera_input_ids,
            history=history,
            result_ids=result_ids,
            audio_evidence=evidence,
            audio_input=audio_status,
        )
        return data, snap, history

    async def _model_call(self, method, messages, turn_id):
        settings = self.system_settings
        if self.end_of_stream:
            settings = {"role": "system", "content": "Session settings: " + json.dumps(
                {**self.model_settings, "end_of_stream": True}, sort_keys=True)}
        messages = [copy.deepcopy(settings), *messages]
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
            require_memory=(False if self.end_of_stream or self.window_memory and method != 'compact' else self.hierarchy),
            end_of_stream=self.end_of_stream,
            window_memory=self.window_memory,
            activity_memory=self.activity_memory,
        )

    def _start_window_review(self, history, fresh=(), cutoff=None):
        """Start the writer alongside the ordinary turn that fills this window."""
        if (not self.window_memory or self.closed or self.end_of_stream
                or history is not self.prompt or self.window_review is not None):
            return None
        camera = self._camera_frame_ids(history) | {f['id'] for f in fresh}
        if len(camera) < self.config.context_frame_budget:
            return None
        self.window_review = asyncio.create_task(
            self._review_memory_window(history, camera, fresh, cutoff), name=f"{self.id}:window-review"
        )
        return self.window_review

    async def _review_memory_window(self, history, camera, fresh, cutoff):
        try:
            await self._write_window_records(history, camera, fresh, cutoff)
        except Exception as error:
            self.trace.emit('memory_window_error', error=f'{type(error).__name__}: {error}')
        finally:
            async with self.window_idle:
                if self.window_review is asyncio.current_task():
                    self.window_review = None
                self.window_idle.notify_all()

    async def _write_window_records(self, history, camera, fresh, cutoff):
        from .window_memory import review_repair, review_request, validate_review

        if cutoff is None:
            cutoff = max(turn['cutoff'] for turn in history.turns)
        fresh = [f for f in fresh if f['id'] not in history.frame_ids()]
        candidates = {**self.memory_schedule.pending,
            **{f['id']: f for f in fresh if f['id'] not in self.memory_schedule.seen}}
        frames = sorted((f for fid, f in candidates.items() if fid in camera),
            key=lambda f: (f['video_time'], f['id']))
        if not frames:
            async with self.window_idle:
                await self.window_idle.wait_for(lambda: not self.window_busy)
                if not self.end_of_stream and not self.closed:
                    reviewed = camera - self.memory_schedule.skipped_frame_ids
                    self._retire_memory_window(history, None, len(reviewed), reviewed == camera,
                                               trigger='frame_count_only')
            return

        request = {'from_frame': frames[0]['id'], 'through_frame': frames[-1]['id']}
        turn_id = f"m{self.model_calls['memory'] + 1}"
        stage = 'handoff' if self.config.split_window_memory else None
        instructions = {
            'time': cutoff, 'review_range': request,
            **review_request(thinking=getattr(self.foreground, 'thinking', False), stage=stage),
        }
        if stage == 'handoff':
            self.trace.emit('memory_handoff_started', turn_id=turn_id, video_time=cutoff)
            instructions['review_stage'] = stage
            instructions['recorded_activity'] = self.workers.memory_handoff_state(self.id, cutoff)
        else:
            instructions['recorded_activity'] = self.workers.memory_write_state(self.id, cutoff)
        if clock := self._clock_observation(cutoff):
            instructions["real_time"] = clock
        prefix = [copy.deepcopy(self.system_settings), *copy.deepcopy(history.messages())]
        visible = {**history.frames(), **{f['id']: f for f in fresh}}
        snapshot = {'frames': list(visible.values()), 'memory_review_frames': frames,
                    'video_time': cutoff}
        operation_id = hashlib.sha256(
            f"{self.id}:window:{frames[0]['id']}:{frames[-1]['id']}:{cutoff}".encode()).hexdigest()[:32]
        plan = {'due': True, 'new': [], 'frames': frames, 'request': request}
        failure = None
        for attempt in range(self.config.max_attempts):
            if self.end_of_stream:
                return
            output = None
            committed = None
            try:
                wire_messages = [*prefix, observation_message(
                    instructions, fresh, indent=2, capture_times=self.capture_clock.frames,
                )]
                self.trace.emit('memory_request', turn_id=turn_id, attempt=attempt + 1,
                    messages=wire_messages, video_time=cutoff,
                    reviewed_frame_ids=[f['id'] for f in frames])
                started = time.monotonic()
                output = await self._request_window_memory(wire_messages, turn_id)
                validate_review(output, stage)
                self.trace.emit('memory_raw', turn_id=turn_id, response=output,
                    elapsed_ms=(time.monotonic() - started) * 1000)
                async with self.window_idle:
                    await self.window_idle.wait_for(lambda: not self.window_busy)
                    if self.end_of_stream or self.closed or self._camera_frame_ids(history) != camera:
                        return
                    records = output['records']
                    if stage == 'handoff':
                        positions = {frame['id']: i for i, frame in enumerate(frames)}
                        starts = [positions.get(record['from_frame'], -1) for record in records]
                        if -1 in starts or starts != sorted(set(starts)):
                            raise ValueError('List distinct, displayed from_frame IDs in chronological order')
                        if instructions['recorded_activity'] is None and (not starts or starts[0] != 0):
                            raise ValueError(f"No earlier activity exists. Set the first from_frame to {frames[0]['id']}.")
                        records = [record | {'id': f'a_{operation_id[:12]}_{i}'}
                                   for i, record in enumerate(records, 1)]
                    committed = self.workers.commit_memory_window(self.id, records,
                        snapshot, operation_id, self.capture_clock.frames)
                    self.memory_schedule.accept(plan)
                    self.trace.emit('memory_turn_committed', turn_id=turn_id, video_time=cutoff,
                        new_camera_frame_ids=[], reviewed_camera_frame_ids=[f['id'] for f in frames],
                        memory_update=request, coverage_complete=True, records=committed,
                        independent_call=True)
                    if stage is None:
                        self._queue_memory_index(snapshot, operation_id, turn_id)
                    self._retire_memory_window(history, turn_id, len(frames), True,
                                               trigger='independent_memory_update')
                    if stage == 'handoff':
                        segments = self.workers.memory_archive_segments(self.id, frames, cutoff)
                        self._queue_window_archive(turn_id, operation_id, cutoff, segments)
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if committed is not None:
                    raise
                failure = exc
                self.trace.emit('memory_protocol_error', turn_id=turn_id, attempt=attempt + 1,
                    error=f'{type(exc).__name__}: {exc}', errors=getattr(exc, 'issues', []),
                    foreground_actions_unchanged=True)
                instructions['repair'] = review_repair(exc, output)
        async with self.window_idle:
            await self.window_idle.wait_for(lambda: not self.window_busy)
            if self.end_of_stream or self.closed or self._camera_frame_ids(history) != camera:
                return
            self.workers.archive_memory_frames(self.id, frames, cutoff, self.capture_clock.frames)
            self.memory_schedule.skip(plan)
            self.trace.emit('memory_window_failed', turn_id=turn_id, video_time=cutoff,
                raw_frames_archived=True, semantic_coverage=False,
                retired_frame_ids=[f['id'] for f in frames],
                reason='independent_memory_update_failed', error=str(failure))
            self._retire_memory_window(history, turn_id, len(frames), False,
                                       trigger='independent_memory_update')

    async def _request_window_memory(self, messages, turn_id):
        # Neither review stage is tied to a foreground generation or a user task.
        self.model_calls['memory'] += 1
        token = WIRE_CONTEXT.set((self.trace, {'turn_id': turn_id, 'module': 'memory'}))
        try:
            return await asyncio.wait_for(self.foreground.memorize(messages), self.config.model_timeout)
        finally:
            WIRE_CONTEXT.reset(token)

    def _queue_window_archive(self, turn_id, operation_id, cutoff, segments):
        self.trace.emit('memory_archive_queued', turn_id=turn_id, segments=segments, video_time=cutoff)
        self.window_archives.append((turn_id, operation_id, cutoff, segments))
        if self.window_archive is None:
            self.window_archive = asyncio.create_task(
                self._archive_windows(), name=f'{self.id}:window-archive')

    async def _archive_windows(self):
        try:
            while self.window_archives:
                turn_id, operation_id, cutoff, segments = self.window_archives.popleft()
                self.trace.emit('memory_archive_started', turn_id=turn_id)
                completed = 0
                for i, segment in enumerate(segments, 1):
                    completed += await self._archive_activity_segment(
                        f'{turn_id}-a{i}', turn_id, f'{operation_id}:{i}', cutoff, segment)
                self.trace.emit('memory_archive_finished', turn_id=turn_id,
                                completed=completed, total=len(segments))
        finally:
            self.window_archive = None

    async def _archive_activity_segment(self, turn_id, window_id, operation_id, cutoff, segment):
        from .window_memory import review_repair, review_request, validate_archive_frames, validate_review

        identity = {'turn_id': turn_id, 'window_turn_id': window_id, 'activity_id': segment['id']}
        frame_ids = segment['frame_ids']
        try:
            frames = self.workers.load_memory_archive_frames(self.id, frame_ids, cutoff)
            bounds = {}
            for key, frame in (('start', frames[0]), ('end', frames[-1])):
                stamp = self.capture_clock.frames.get(frame['id'])
                if self.capture_clock.inject:
                    clock = self._clock_observation(frame['video_time'])
                    bounds[key] = iso(stamp, self.capture_clock.zone) if stamp is not None else clock['capture_time']
                else:
                    bounds[key] = frame['video_time']
            instructions = {
                'review_stage': 'archive',
                'time': frames[-1]['video_time'],
                'activity_scope': {
                    'id': segment['id'], 'activity': segment['activity'], 'time': bounds,
                    'from_frame': frame_ids[0], 'through_frame': frame_ids[-1],
                },
                **review_request(thinking=getattr(self.foreground, 'thinking', False), stage='archive'),
            }
            if clock := self._clock_observation(instructions['time']):
                instructions['real_time'] = clock
            for attempt in range(1, self.config.max_attempts + 1):
                output = None
                try:
                    messages = [copy.deepcopy(self.system_settings), observation_message(
                        instructions, frames, indent=2, capture_times=self.capture_clock.frames)]
                    self.trace.emit('memory_archive_request', **identity, attempt=attempt,
                                    messages=messages, frame_ids=frame_ids)
                    started = time.monotonic()
                    output = await self._request_window_memory(messages, turn_id)
                    validate_review(output, 'archive')
                    self.trace.emit('memory_archive_raw', **identity, response=output,
                                    elapsed_ms=(time.monotonic() - started) * 1000)
                    validate_archive_frames(output, frame_ids)
                    async with self.lock:
                        # Publish at the current frontier. The cited frames keep their
                        # original observation times and remain in the frozen scope.
                        published = self.video_time
                        committed = self.workers.commit_memory_archive(
                            self.id, segment['id'], output, frames, published, operation_id)
                        self.trace.emit('memory_archive_committed', **identity, frame_ids=frame_ids,
                                        video_time=published, records=committed)
                        if not self.closed:
                            self._queue_memory_index({'video_time': published}, operation_id, turn_id)
                    return True
                except Exception as exc:
                    self.trace.emit('memory_archive_error', **identity, attempt=attempt,
                                    error=f'{type(exc).__name__}: {exc}')
                    if attempt == self.config.max_attempts:
                        raise
                    instructions['repair'] = review_repair(exc, output)
        except Exception as exc:
            self.trace.emit('memory_archive_failed', **identity, error=f'{type(exc).__name__}: {exc}')
            return False

    def _retire_memory_window(self, history, turn_id, reviewed, semantic_coverage, *, trigger):
        before_frames = len(history.frame_ids())
        checkpoint = history.commit_rotation()
        cutoff = checkpoint['cutoff']
        self.memory_flush_requested = False
        self.trace.emit('context_rotated', turn_id=turn_id, model_calls=0,
            trigger=trigger, scope='full_context', frame_budget=self.config.context_frame_budget,
            before_frames=before_frames, reviewed_camera_frames=reviewed, after_frames=0,
            previous_cutoff=cutoff, memory_published_through=cutoff, semantic_coverage=semantic_coverage)
        for task in self.instructions.values():
            event = task.get('pending')
            if event:
                event['snapshot'].update(self._capture(event['video_time']))
        for uid, source in self.inputs.items():
            if uid not in self.handled_inputs:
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
                pre_rotation_flush = False
                async with self.window_idle:
                    self._start_window_review(self.prompt)
                    # A full window can continue processing observations without
                    # new camera images while the independent writer runs.
                    while (self.window_review is not None and not self.closed and not self.end_of_stream
                           and any(f.id not in self.memory_schedule.seen for f in self.pending_frames)):
                        await self.window_idle.wait()
                    if self.closed:
                        break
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
                        and not self.end_of_stream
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
                    self.window_busy = self.window_memory
                boundary_review = None
                try:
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
                    if generation != self.generation:
                        raise asyncio.CancelledError
                    # Fix the new input before compaction: removed historical images
                    # must not be reintroduced merely because they left the prefix.
                    fresh = snapshot["frames"]
                    camera_input_ids = snapshot.pop("camera_input_ids")
                    if not self.end_of_stream and len(fresh) > self._context_capacity():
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
                                from .window_memory import activity_briefs
                                data['activities'] = activity_briefs(self.workers.activity_overview(
                                    self.id, candidate.checkpoint['cutoff']))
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
                                and (not self.window_memory or f["id"] in camera_input_ids)
                            ],
                        )
                        if self.hierarchy:
                            # Freeze read visibility with this context, including
                            # task branches and queued asynchronous tool calls.
                            # Current-window writes are stored/indexed normally;
                            # only a committed full-context rotation publishes them.
                            if not self.window_memory:
                                snapshot["memory_read_cutoff"] = (history.checkpoint or {}).get("cutoff")
                            if self.end_of_stream:
                                # Retain/archive final camera originals, but never
                                # schedule semantic writes or retire their context.
                                plan = {"due": False, "new": [f for f in snapshot["new_camera_frames"]
                                    if f["id"] not in self.memory_schedule.seen],
                                    "frames": [], "request": None}
                            else:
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
                            if not self.window_memory:
                                data["memory_update"] = plan["request"] if plan["due"] else False
                                if plan["due"]:
                                    snapshot["memory_update"] = plan["request"]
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
                        delta = observation_delta(data, observed_state, history, window_memory=self.window_memory)
                        if self.end_of_stream:
                            delta["end_of_stream"] = True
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
                    observation = observation_message(
                        delta, fresh, capture_times=self.capture_clock.frames if self.window_memory else None,
                    )
                    messages = [*history.messages(), observation]
                    if self.window_memory:
                        boundary_review = self._start_window_review(
                            history, snapshot["new_camera_frames"], snapshot["video_time"]
                        )
                    for attempt in range(self.config.max_attempts):
                        output = None
                        try:
                            output = await self._model_call("act", messages, turn_id)
                            async with self.lock:
                                if generation != self.generation:
                                    raise asyncio.CancelledError
                                execution = bind_actions(self, output, data, snapshot)
                                proposed = self._prepare(execution, snapshot, data)
                                self._commit(execution, proposed, snapshot, data, turn_id)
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
                                    camera_frame_ids=[f["id"] for f in snapshot["new_camera_frames"]]
                                    if self.window_memory else None,
                                )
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
                                    "status": "ok",
                                    "controller": "single_foreground_react",
                                    "output": output,
                                }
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
                finally:
                    if self.window_memory:
                        cancelled_review = None
                        async with self.window_idle:
                            self.window_busy = False
                            if (boundary_review is not None and self.window_review is boundary_review
                                    and len(self._camera_frame_ids(self.prompt)) < self.config.context_frame_budget):
                                self.window_review = None
                                boundary_review.cancel()
                                cancelled_review = boundary_review
                            self.window_idle.notify_all()
                        if cancelled_review is not None:
                            await asyncio.gather(cancelled_review, return_exceptions=True)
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
            **({'rgb_filter':self.rgb_filter.summary()} if self.config.rgb_filter_enabled else {}),
        }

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
            if self.end_of_stream:
                plan = {"due": False, "new": plan["new"], "frames": [], "request": None}
            frames = plan["frames"] if plan["due"] else plan["new"]
            self.workers.archive_memory_frames(
                self.id, frames, snapshot["video_time"], self.capture_clock.frames
            )
            if self.end_of_stream:
                self.memory_schedule.accept(plan)
            elif self.window_memory:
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
            camera_frame_ids=[f["id"] for f in snapshot["new_camera_frames"]]
            if self.window_memory else None,
        )
        self.skipped_turns.append(record)
        if self.window_memory and not self.end_of_stream and snapshot['memory_plan']['due']:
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

    def _new_task(self, op, source):
        kind, policy = MODES[op["mode"]]
        task = {
            "id": op["task_id"],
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
        return task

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
                proposed[tid] = self._new_task(op, task_source(op))
                changed.add(tid)
                continue
            task = proposed.get(tid)
            if not task or task["status"] in {"cancelled", "completed"}:
                raise ValueError(f"Task {tid} is unknown or already ended")
            if task["revision"] != op["revision"]:
                raise ValueError(
                    "Task changed after action binding; retry against current execution state"
                )
            if name in {"terminate", "wait_for_user"}:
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
        event_targets = set(output["_speech_tasks"]) if output["speech"]["text"].strip() else set()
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
        speech = output["speech"]["text"]
        speaking = bool(speech.strip())
        transitions = set(output["_terminate"]) | set(output["_wait_for_user"])
        if speaking:
            for tid in output["_speech_tasks"]:
                task = proposed.get(tid)
                if not task or task["status"] != "active":
                    raise ValueError("Speech targets an inactive/unknown task")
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
        # Consuming an input records that the model has seen it. It does not
        # attribute any reply to that input or to a task: speech.focus alone
        # determines that. This also lets independent chat release queue slots.
        handled = set(allowed)
        return proposed, changed, tools, handled, argument_errors

    def _commit(self, output, prepared, snapshot, data, turn_id):
        tasks, changed, tools, handled, argument_errors = prepared
        if self.hierarchy and not self.end_of_stream and data.get("memory_update"):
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
            if self.end_of_stream:
                plan = {"due": False, "new": plan["new"], "frames": [], "request": None}
            if not plan["due"]:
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
        speech = output["speech"]["text"]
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
            provenance_sources = set()
            for tid in output["_speech_tasks"]:
                sources = tasks[tid].get('goal_source_input_ids') or tasks[tid].get('source_input_ids') or []
                provenance_sources.update(sources)
                # Batch provenance is not an assignment of every input to this
                # task. Ambiguous input-level ownership must stay unassigned.
                if len(sources) == 1:
                    answer_sources.update(sources)
            self.jobs[jid] = {
                "id": jid,
                "kind": "answer",
                "status": "ready",
                "task_id": primary_task,
                "source_input_ids": sorted(answer_sources),
                "provenance_input_ids": sorted(provenance_sources),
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
        if not speech.strip():
            for tid, task in self.instructions.items():
                pending = task.get("pending")
                if (
                    task["kind"] == "question"
                    or not pending
                ):
                    continue
                if any(
                    (j.get("task_id") == tid or tid in j.get("task_revisions", {}))
                    and self._current(j)
                    and j["status"] in {"queued", "running", "ready"}
                    for j in self.jobs.values()
                ):
                    continue
                # A later observation may finish an inspection silently. Do
                # not pin a standing task to the tool's original video cutoff.
                task["pending"] = None
                self.trace.emit(
                    "task_event_retired",
                    task_id=tid,
                    event_id=pending["id"],
                    reason="silent_evaluation_complete",
                )

    def _continue_idle_questions(self):
        """No automatic tool/question continuation without a new observation."""
        return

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
                job['delivery_video_time']=self.video_time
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
            if self.waiters and not self.reasons:
                self._queue("tick", external=True)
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

    async def wait_idle(self, timeout=30, *, include_tools=True):
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if any(
                j["kind"] == "answer" and j["status"] == "ready" and self._current(j)
                for j in self.jobs.values()
            ):
                return True
            pending = [
                j["future"]
                for j in self.jobs.values()
                if include_tools and j.get("future") and not j["future"].done()
            ]
            pending += [
                f
                for f in (
                    self.runner,
                    self.window_review if include_tools else None,
                    self.window_archive if include_tools else None,
                    self.transcription.runner if include_tools and self.transcription else None,
                )
                if f and not f.done()
            ]
            if not pending:
                return True
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )

    async def finish_stream(self, *, timeout=None, on_round=None):
        """Drain public tools after the last frame, without context maintenance.

        A completed/failed tool receipt enables one frozen-time foreground turn.
        The caller can deliver and persist every intermediate reply through the
        awaited callback. No tool receipt means no extra empty model call.
        """
        if timeout is not None and (type(timeout) not in (int, float)
                or not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be a nonnegative number or None")
        deadline = None if timeout is None else time.monotonic() + timeout
        rounds = 0

        def remaining():
            value = None if deadline is None else deadline - time.monotonic()
            if value is not None and value <= 0:
                raise TimeoutError("End-of-stream tool drain timed out")
            return value

        async def wait_futures(futures):
            if not futures:
                return
            _, pending = await asyncio.wait(futures, timeout=remaining())
            if pending:
                raise TimeoutError("End-of-stream tool drain timed out")

        async def deliver():
            if on_round is not None:
                callback = on_round(remaining())
                if deadline is None:
                    await callback
                else:
                    await asyncio.wait_for(callback, remaining())

        def check_decision():
            decision = self.last_decision or {}
            if decision.get("status") in {"error", "skipped"}:
                raise HarnessError("end_of_stream_" + decision["status"],
                    decision.get("error", "End-of-stream foreground did not commit"))
            if self.closed:
                raise HarnessError("end_of_stream_closed", "Session closed before tool drain completed")

        async with self.stream_finish_lock:
            async with self.lock:
                if self.closed:
                    raise HarnessError("end_of_stream_closed", "Session is closed")
                self._mark_end_of_stream()
            try:
                # The final real observation can still be in flight when a caller
                # starts draining. Do not overlap its inference or delivery.
                await wait_futures([self.runner] if self.runner and not self.runner.done() else [])
                await deliver()
                check_decision()
                while not self.end_of_stream_done:
                    remaining()
                    async with self.lock:
                        public = [job for job in self.jobs.values()
                            if job["kind"] in self.model_settings["enabled_tools"]
                            and self._current(job)]
                        cancelled = [job for job in public
                            if job["status"] == "cancelled"
                            and job["id"] not in self.prompt.consumed_results]
                        if cancelled:
                            raise HarnessError("end_of_stream_cancelled",
                                "A pending tool was cancelled: " + ", ".join(j["id"] for j in cancelled))
                        pending = [job for job in public if job["status"] in {"queued", "running"}]
                        futures = [job["future"] for job in pending if job.get("future")]
                        if len(futures) != len(pending):
                            raise HarnessError("end_of_stream_tool_unavailable",
                                "Pending tool has no executable future")
                    await wait_futures(futures)
                    async with self.lock:
                        if self.closed:
                            raise HarnessError("end_of_stream_closed", "Session closed while waiting for tools")
                        for job in public:
                            if not self._current(job):
                                continue
                            if job["status"] == "cancelled" or (
                                    job["status"] in {"queued", "running"}
                                    and job.get("future") and job["future"].cancelled()):
                                raise HarnessError("end_of_stream_cancelled",
                                    "A pending tool was cancelled: " + job["id"])
                            if job["status"] in {"queued", "running"}:
                                raise HarnessError("end_of_stream_tool_unavailable",
                                    "Tool future ended without a receipt: " + job["id"])
                        results = [job for job in self.jobs.values()
                            if job["kind"] in self.model_settings["enabled_tools"]
                            and self._current(job) and job["status"] in {"completed", "failed"}
                            and job["id"] not in self.prompt.consumed_results]
                        if not results:
                            self.end_of_stream_done = True
                            self._checkpoint()
                            break
                        previous_turn = self.turn_count
                        self._queue("stream_tail")
                        waiter = asyncio.get_running_loop().create_future()
                        self.waiters.append((self.work_seq, waiter))
                    try:
                        if deadline is None:
                            await asyncio.shield(waiter)
                        else:
                            await asyncio.wait_for(asyncio.shield(waiter), remaining())
                    except asyncio.TimeoutError as exc:
                        raise TimeoutError("End-of-stream foreground timed out") from exc
                    rounds += 1
                    await deliver()
                    check_decision()
                    if self.turn_count <= previous_turn:
                        raise HarnessError("end_of_stream_interrupted", "Tail decision did not complete")
                    # Every successful tail turn consumes all receipts visible at
                    # the frozen stream cutoff. A tool-free reply ends the drain.
                    if not self.last_decision["output"]["tools"]:
                        self.end_of_stream_done = True
                        self._checkpoint()
                result = {"status": "completed", "rounds": rounds, "video_time": self.video_time}
                self.trace.emit("end_of_stream_completed", **result)
                return result
            except BaseException:
                self.end_of_stream_done = False
                self._checkpoint()
                raise

    async def flush_memory(self):
        """Legacy compatibility; full-window mode never reviews a short tail."""
        if self.window_memory or self.end_of_stream:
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
            if self.window_review is not None and not self.window_review.done():
                pending.append(self.window_review)
            for future in pending:
                future.cancel()
            if self.window_archive is not None:
                pending.append(self.window_archive)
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

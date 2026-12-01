"""Tools for the foreground ReAct loop. There is no parser/decision/answer worker."""

from itertools import groupby

from .pi_delegate import PiDelegate
from .memory import EvidenceStore
from .hierarchical_memory import HierarchicalMemory
from .activity_memory import ActivityMemory
from .memory_schema import MEMORY_TOOLS
from .transcription import ASRClient


class Workers:
    def __init__(self, config, directory):
        self.config = config
        runtime = config.get("runtime", {})
        self.hierarchical = runtime.get(
            "hierarchical_memory_enabled", False
        ) and runtime.get("visual_memory_enabled", True)
        self.activity_based = self.hierarchical
        self.memory = (
            (
                ActivityMemory(
                    directory,
                    config.get("embedding"),
                    config.get("retrieval_k", 8),
                    real_time_enabled=runtime.get("real_time_enabled", False),
                    real_time_injection=runtime.get("real_time_injection", False),
                    timezone=runtime.get("real_time_timezone", "Asia/Shanghai"),
                    clock_source=runtime.get("real_time_source", "real"),
                )
                if self.hierarchical
                else EvidenceStore(
                    directory, config.get("embedding"), config.get("retrieval_k", 8)
                )
            )
            if config.get("runtime", {}).get("visual_memory_enabled", True)
            else None
        )
        self.transcriber = (
            ASRClient(config["transcription"]) if config.get("transcription") else None
        )
        cfg = config.get("background")
        self.background = (
            PiDelegate(cfg, directory)
            if cfg
            else None
        )

    @property
    def available_tools(self):
        return (
            (
                ["memory_retrieve", "memory_inspect", "memory_browse"]
                if self.hierarchical
                else ["memory_retrieve", "memory_inspect"]
            )
            if self.memory
            else []
        ) + (["delegate"] if self.background else [])

    def observe_frames(self, session_id, frames, cutoff, capture_times=None):
        if self.hierarchical:
            self.memory.observe_frames(session_id, frames, cutoff, capture_times)

    def memory_catalog(self, session_id, cutoff):
        return self.memory.catalog(session_id, cutoff) if self.hierarchical else None

    def activity_overview(self, session_id, cutoff):
        return self.memory.activity_overview(session_id, cutoff) if self.activity_based else []

    def memory_state(self, session_id, cutoff):
        return (
            self.memory.recording_state(session_id, cutoff,
                **({'representatives_only':self.config.get('runtime',{}).get('memory_on_rotation',True)} if self.activity_based else {}))
            if self.hierarchical
            else None
        )

    def memory_write_state(self, session_id, cutoff):
        return self.memory.activity_write_state(session_id, cutoff) if self.activity_based else self.memory_state(session_id, cutoff)

    def commit_memory(
        self, session_id, records, snapshot, capture_times=None, *, recorded_at=None
    ):
        return self.memory.commit_turn(
            session_id,
            records,
            snapshot["frames"],
            snapshot.get("memory_review_frames", snapshot["new_camera_frames"]),
            snapshot["video_time"],
            capture_times,
            snapshot.get("memory_refs"),
            recorded_at=recorded_at,
            unanchored_at_cutoff=bool(snapshot.get("memory_update")),
        )

    def archive_memory_frames(self, session_id, frames, cutoff, capture_times=None):
        self.memory.observe_frames(
            session_id,
            frames,
            cutoff,
            capture_times,
            refresh=False,
            include_hierarchy=False,
        )

    def commit_memory_window(self, session_id, records, snapshot, operation_id, capture_times=None):
        return self.memory.commit_activity_patches(session_id, records, snapshot['frames'],
            snapshot['memory_review_frames'], snapshot['video_time'], operation_id, capture_times)

    def memory_handoff_state(self, session_id, cutoff):
        active = self.memory._current(session_id, cutoff)
        return self.memory._activity_record(session_id, active, cutoff) if active is not None else None

    def memory_archive_segments(self, session_id, frames, cutoff):
        segments = []
        for ident, group in groupby(frames, key=lambda frame:
                self.memory._activity_frame_owner(session_id, frame['video_time'], cutoff)):
            part = [frame['id'] for frame in group]
            record = self.memory._activity_record(session_id, ident, cutoff)
            segments.append({**record, 'frame_ids': part})
        return segments

    def load_memory_archive_frames(self, session_id, frame_ids, cutoff):
        return [self.memory._frame(session_id, fid, cutoff) for fid in frame_ids]

    def commit_memory_archive(self, session_id, activity_id, details, frames, cutoff, operation_id):
        records = [{'id': activity_id, **details}] if details else []
        return self.memory.commit_activity_patches(session_id, records, frames, frames, cutoff,
            operation_id, scoped_archive=True)

    def validate_memory_call(self, kind, session_id, arguments, snapshot):
        if self.memory is None:
            raise ValueError("Visual memory is disabled for this run")
        self.memory.validate_call(
            kind,
            session_id,
            arguments,
            snapshot["frames"],
            snapshot["video_time"],
            snapshot.get("memory_refs"),
        )

    async def run(self, kind, payload):
        args = payload["arguments"]
        read_scope = (
            {
                "archive_cutoff": payload.get("memory_read_cutoff"),
                "exclude_frame_ids": [
                    f["id"] for f in payload.get("frames", [])
                    if f.get("source_frame_id", f["id"]) == f["id"]
                ],
                "exclude_observation_ids": payload.get("memory_visible_observation_ids", ()),
            }
            if self.hierarchical else {}
        )
        if payload.get('window_memory'):
            read_scope.pop('archive_cutoff', None)
            read_scope.pop('exclude_observation_ids', None)
            if payload.get('memory_context_retired'):
                read_scope['exclude_frame_ids']=[]
        if kind in MEMORY_TOOLS and self.memory is None:
            raise ValueError("Visual memory is disabled for this run")
        if kind == "memory_index":
            return await self.memory.finish_index(
                payload["session_id"],
                payload["video_time"],
                payload["meta"]["logical_id"],
            )
        if kind == "memory_browse":
            return await self.memory.browse(
                payload["session_id"],
                args,
                payload["video_time"],
                known_ids=payload.get("memory_refs"),
                **read_scope,
            )
        if kind == "keyframe_write":
            raise ValueError('Model-selected image writes are disabled; originals are archived automatically')
        if kind == "memory_retrieve":
            return await self.memory.search(
                payload["session_id"],
                cutoff=payload["video_time"],
                arguments=args,
                frames=payload["frames"],
                known_ids=payload.get("memory_refs"),
                image_budget=payload.get("memory_image_budget"),
                **read_scope,
            )
        if kind == 'memory_inspect':
            return await self.memory.inspect(
                payload["session_id"],
                args,
                payload["video_time"],
                frames=payload["frames"],
                known_ids=payload.get("memory_refs"),
                image_budget=payload.get("memory_image_budget"),
                **read_scope,
            )
        if kind != "delegate":
            raise ValueError(f"Unknown tool: {kind}")
        if not self.background:
            raise ValueError("Background endpoint is not configured")
        return await self.background.solve(payload)

    async def close(self):
        if self.transcriber:
            await self.transcriber.close()
        if self.background:
            await self.background.close()
        if self.memory:
            await self.memory.close()

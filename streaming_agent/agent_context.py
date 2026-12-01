"""Whole-context compaction; authoritative execution state lives outside history."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    visual_memory_enabled: bool = True
    profile_memory_enabled: bool = True
    hierarchical_memory_enabled: bool = False
    structured_handoff_enabled: bool = False
    real_time_enabled: bool = False
    real_time_injection: bool = False
    real_time_timezone: str = "Asia/Shanghai"
    real_time_origin: str | None = None
    real_time_source: str = "real"
    input_buffer_frames: int = 16
    context_frame_budget: int = 128
    extra_image_budget: int = 128
    rgb_filter_enabled: bool = False
    rgb_filter_max_gap_seconds: float = 2.0
    rgb_filter_global_threshold: float = 0.025
    rgb_filter_local_threshold: float = 0.10
    rgb_filter_pixel_threshold: float = 0.12
    memory_update_interval_rounds: int = 1
    memory_on_rotation: bool = True
    split_window_memory: bool = False
    audio_context_segments: int = 16
    max_active_tasks: int = 8
    max_jobs: int = 32
    background_concurrency: int = 2
    model_timeout: float | None = 120
    worker_timeout: float | None = 300
    max_attempts: int = 2
    skip_invalid_turns: bool = True
    max_result_turns: int = 16
    observation_interval: float = 0.25
    max_pending_inputs: int = 64
    result_preview_chars: int = 2400

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if name in {
                "visual_memory_enabled",
                "profile_memory_enabled",
                "hierarchical_memory_enabled",
                "structured_handoff_enabled",
                "memory_on_rotation",
                "split_window_memory",
                "real_time_enabled",
                "real_time_injection",
                "skip_invalid_turns",
                "rgb_filter_enabled",
            }:
                if type(value) is not bool:
                    raise ValueError(f"{name} must be boolean")
                continue
            if name == "real_time_timezone":
                from zoneinfo import ZoneInfo

                ZoneInfo(value)
                continue
            if name == "real_time_source":
                if value not in {"real", "simulated"}:
                    raise ValueError("real_time_source must be real or simulated")
                continue
            if name == "real_time_origin":
                if value is not None:
                    from .real_time import epoch

                    epoch(value)
                continue
            if name in {"model_timeout", "worker_timeout"} and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
            if name not in {
                "model_timeout",
                "worker_timeout",
                "observation_interval",
                "rgb_filter_max_gap_seconds",
                "rgb_filter_global_threshold",
                "rgb_filter_local_threshold",
                "rgb_filter_pixel_threshold",
            } and not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if name in {"observation_interval", "extra_image_budget"}:
                if value < 0:
                    raise ValueError(f"{name} must be nonnegative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.context_frame_budget < self.input_buffer_frames:
            raise ValueError("context_frame_budget must cover one input buffer")
        from .rgb_filter import RGBFilterConfig
        RGBFilterConfig.from_runtime(self)
        if self.structured_handoff_enabled and not (
            self.hierarchical_memory_enabled and self.visual_memory_enabled
        ):
            raise ValueError("Structured handoff requires hierarchical visual memory")
        if self.real_time_injection and not self.real_time_enabled:
            raise ValueError("Real-time injection requires real-time indexing")


def estimate_tokens(value):
    """Legacy diagnostic estimate only; never used to trigger or split compaction."""
    if isinstance(value, dict) and value.get("type") == "image_url":
        return 1024  # Not the provider tokenizer; retained for trace comparison.
    if isinstance(value, dict):
        return (
            sum(estimate_tokens(k) + estimate_tokens(v) for k, v in value.items()) + 4
        )
    if isinstance(value, list):
        return sum(estimate_tokens(v) for v in value) + 2
    return (len(json.dumps(value, ensure_ascii=False).encode()) + 2) // 3


class PromptHistory:
    """Append-only exchanges until one checkpoint replaces the whole working history."""

    def __init__(self, config):
        self.config = config
        self.turns = []
        self.checkpoint = None
        self.version = 0
        self.compacted_knowledge = {}
        # Consumption survives compaction. Old tool images must not be silently
        # injected again each time their original turn is summarized away.
        self.consumed_results = {}

    def fork(self, cutoff):
        branch = PromptHistory(self.config)
        branch.checkpoint = (
            copy.deepcopy(self.checkpoint)
            if self.checkpoint and self.checkpoint["cutoff"] <= cutoff
            else None
        )
        branch.turns = copy.deepcopy([t for t in self.turns if t["cutoff"] <= cutoff])
        branch.version = self.version
        branch.compacted_knowledge = (
            copy.deepcopy(self.compacted_knowledge) if branch.checkpoint else {}
        )
        branch.consumed_results = {
            jid: at for jid, at in self.consumed_results.items() if at <= cutoff
        }
        return branch

    def replace_with(self, candidate):
        """Commit a fully successful compaction transaction, preserving references."""
        self.turns = candidate.turns
        self.checkpoint = candidate.checkpoint
        self.version = candidate.version
        self.consumed_results = candidate.consumed_results
        self.compacted_knowledge = candidate.compacted_knowledge

    def known_state(self):
        return (
            self.turns[-1].get("knowledge", {})
            if self.turns
            else self.compacted_knowledge
        )

    def messages(self):
        messages = []
        if self.checkpoint and self.checkpoint.get("mode") != "structured_handoff":
            messages.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {"context_checkpoint": self.checkpoint},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
        return messages + [m for t in self.turns for m in t["messages"]]

    def frame_ids(self):
        return {fid for turn in self.turns for fid in turn["frame_ids"]}

    def frames(self):
        """All original images still present in the one working context."""
        result = {}
        for turn in self.turns:
            for message in turn["messages"]:
                if not isinstance(message["content"], list):
                    continue
                for block in message["content"]:
                    if block.get("type") == "image_url":
                        result[block["frame_id"]] = {
                            "id": block["frame_id"],
                            "video_time": block["video_time"],
                            "image": block["image_url"]["url"],
                        }
        return result

    def append(
        self, observation, output, cutoff, frame_ids, result_ids=(), *, knowledge=None,
        camera_frame_ids=None,
    ):
        self.consumed_results.update({jid: cutoff for jid in result_ids})
        self.turns.append(
            {
                "cutoff": cutoff,
                "frame_ids": list(frame_ids),
                **({"camera_frame_ids": list(camera_frame_ids)} if camera_frame_ids is not None else {}),
                "knowledge": copy.deepcopy(knowledge or {}),
                "messages": [
                    copy.deepcopy(observation),
                    {
                        "role": "assistant",
                        "content": getattr(output, "raw_text", None)
                        or json.dumps(output, ensure_ascii=False, sort_keys=True),
                    },
                ],
            }
        )

    def append_skipped(
        self, observation, notice, cutoff, frame_ids, result_ids=(), *, knowledge=None,
        camera_frame_ids=None,
    ):
        """Keep seen input and a harness receipt, without inventing model output."""
        self.consumed_results.update({jid: cutoff for jid in result_ids})
        self.turns.append(
            {
                "cutoff": cutoff,
                "frame_ids": list(frame_ids),
                **({"camera_frame_ids": list(camera_frame_ids)} if camera_frame_ids is not None else {}),
                "knowledge": copy.deepcopy(knowledge or {}),
                "messages": [
                    copy.deepcopy(observation),
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"harness_notice": notice}, ensure_ascii=False, sort_keys=True
                        ),
                    },
                ],
                "skipped": True,
            }
        )

    def over_budget(self, incoming_frames=0):
        return (
            len(self.frame_ids()) + incoming_frames > self.config.context_frame_budget
        )

    def commit_compaction(self, result):
        """Called on a candidate only after the model summarized all messages()."""
        if not self.turns:
            raise ValueError("Cannot compact empty working history")
        self.version += 1
        self.compacted_knowledge = copy.deepcopy(self.known_state())
        self.checkpoint = {
            **copy.deepcopy(result),
            "cutoff": max(t["cutoff"] for t in self.turns),
            "version": self.version,
            "compacted_turns": len(self.turns),
        }
        self.turns.clear()
        return copy.deepcopy(self.checkpoint)

    def commit_rotation(self):
        """No model call: authoritative tree, task notes and dialogue are restored next."""
        if not self.turns:
            raise ValueError("Cannot rotate empty history")
        self.version += 1
        self.compacted_knowledge = copy.deepcopy(self.known_state())
        self.checkpoint = {
            "mode": "structured_handoff",
            "cutoff": max(t["cutoff"] for t in self.turns),
            "version": self.version,
            "compacted_turns": len(self.turns),
        }
        self.turns.clear()
        return copy.deepcopy(self.checkpoint)

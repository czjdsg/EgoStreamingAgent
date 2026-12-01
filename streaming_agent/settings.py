"""Benchmark presets plus explicit feature overrides; no implicit cross-case memory."""

import copy

from .profile_memory import DisabledProfileMemory, ProfileMemory


BENCHMARK_PRESETS = {
    "ipibench": {},
    "egoproactive": {"visual_memory_enabled": True, "profile_memory_enabled": False},
    "egoconv": {"visual_memory_enabled": True, "profile_memory_enabled": False},
    "egolongqa": {"visual_memory_enabled": True, "profile_memory_enabled": False},
    "ovobench": {"visual_memory_enabled": True, "profile_memory_enabled": False},
    "streamingbench": {"visual_memory_enabled": True, "profile_memory_enabled": False},
}


def resolve_settings(
    settings,
    *,
    benchmark=None,
    visual_memory=None,
    profile_memory=None,
    input_buffer_frames=None,
):
    result = copy.deepcopy(settings)
    runtime = result.setdefault("runtime", {})
    # Configuration-file compatibility only: this now controls pending input,
    # never a second model-visible context window.
    legacy_buffer = runtime.pop("window_frames", None)
    if legacy_buffer is not None:
        runtime.setdefault("input_buffer_frames", legacy_buffer)
    if benchmark:
        presets = {**BENCHMARK_PRESETS, **settings.get("benchmark_presets", {})}
        if benchmark not in presets:
            raise ValueError(f"Unknown benchmark preset: {benchmark}")
        runtime.update(presets[benchmark])
        result["benchmark"] = benchmark
    # Old token and partial-compaction knobs cannot change the new policy:
    # only frame overflow triggers one whole-context replacement.
    for retired in (
        "history_budget_tokens",
        "compact_chunk_tokens",
        "history_keep_recent",
        "compact_chunk_frames",
        "max_compactions_per_turn",
    ):
        runtime.pop(retired, None)
    for name, override in (
        ("visual_memory_enabled", visual_memory),
        ("profile_memory_enabled", profile_memory),
    ):
        if override is not None:
            if override not in {"on", "off"}:
                raise ValueError(f"{name} override must be on/off")
            runtime[name] = override == "on"
    if input_buffer_frames is not None:
        if type(input_buffer_frames) is not int or input_buffer_frames < 1:
            raise ValueError("input_buffer_frames must be a positive integer")
        runtime["input_buffer_frames"] = input_buffer_frames
    if not runtime.get("visual_memory_enabled", True):
        runtime["hierarchical_memory_enabled"] = False
        runtime["structured_handoff_enabled"] = False
    if benchmark:
        # A deterministic simulated date supports calendar queries without
        # claiming the benchmark footage was recorded on the execution date.
        from .real_time import SIMULATED_ORIGIN
        simulated = runtime.get("hierarchical_memory_enabled", False)
        runtime["real_time_enabled"] = simulated
        runtime["real_time_injection"] = simulated
        origin = runtime.pop("benchmark_time_origin", None)
        if simulated:
            if origin is None and runtime.get("real_time_source") == "simulated":
                origin = runtime.get("real_time_origin")
            runtime["real_time_source"] = "simulated"
            runtime["real_time_origin"] = SIMULATED_ORIGIN if origin is None else origin
    return result


def profile_store(settings, fallback):
    cfg = settings.get("profile_memory", {})
    if not settings.get("runtime", {}).get("profile_memory_enabled", True):
        return DisabledProfileMemory(cfg.get("profile_id", "disabled"))
    return ProfileMemory(
        cfg.get("directory", fallback),
        cfg.get("profile_id", "local-user"),
        cfg.get("max_entries", 128),
    )


def add_feature_arguments(parser):
    add_input_buffer_argument(parser)
    parser.add_argument(
        "--benchmark",
        help="Apply a benchmark preset (ipibench, egoproactive, egoconv, egolongqa, ovobench, streamingbench, or a configured preset)",
    )
    parser.add_argument(
        "--visual-memory",
        choices=("on", "off"),
        help="Override visual scene/keyframe memory",
    )
    parser.add_argument(
        "--profile-memory",
        choices=("on", "off"),
        help="Override durable personal preferences",
    )


def add_input_buffer_argument(parser, *, wearable=False):
    names = ["--input-buffer-frames"]
    if wearable:
        names.append("--frame-batch")
    parser.add_argument(
        *names,
        type=int,
        dest="input_buffer_frames",
        help=(
            "Maximum new video frames buffered for a model turn (config default: 16). "
            "Does not restrict retained context. Wearable also uses this as its sampling batch size."
        ),
    )

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streaming_agent.agent_context import AgentConfig
from streaming_agent.profile_memory import DisabledProfileMemory, ProfileMemory
from streaming_agent.runtime import Session
from streaming_agent.settings import BENCHMARK_PRESETS, profile_store, resolve_settings
from streaming_agent.workers import Workers as RealWorkers
from .fixtures_react import Model, Workers, frame, output, call


class MemoryFlagTests(unittest.IsolatedAsyncioTestCase):
    def test_benchmark_defaults_and_explicit_ablation_override(self):
        base = {
            "runtime": {"profile_memory_enabled": True, "visual_memory_enabled": False}
        }
        for benchmark in BENCHMARK_PRESETS.keys() - {"ipibench"}:
            preset = resolve_settings(base, benchmark=benchmark)
            self.assertTrue(preset["runtime"]["visual_memory_enabled"])
            self.assertFalse(preset["runtime"]["profile_memory_enabled"])
            override = resolve_settings(
                base, benchmark=benchmark, visual_memory="off", profile_memory="on"
            )
            self.assertFalse(override["runtime"]["visual_memory_enabled"])
            self.assertTrue(override["runtime"]["profile_memory_enabled"])
        self.assertTrue(base["runtime"]["profile_memory_enabled"])

    def test_ipibench_preserves_configured_memory_flags_until_overridden(self):
        base = {"runtime": {"visual_memory_enabled": False, "profile_memory_enabled": True}}
        runtime = resolve_settings(base, benchmark="ipibench")["runtime"]
        self.assertFalse(runtime["visual_memory_enabled"])
        self.assertTrue(runtime["profile_memory_enabled"])

        runtime = resolve_settings(
            base, benchmark="ipibench", visual_memory="on", profile_memory="off"
        )["runtime"]
        self.assertTrue(runtime["visual_memory_enabled"])
        self.assertFalse(runtime["profile_memory_enabled"])

    async def test_disabled_profile_never_opens_or_reads_existing_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = ProfileMemory(root / "personal", "person")
            existing.apply(
                [
                    {
                        "op": "remember",
                        "key": "brief",
                        "value": "short",
                        "category": "preference",
                        "source_input_id": "u1",
                        "source_quote": "short",
                    }
                ],
                {"u1": {"id": "u1", "text": "short", "video_time": 0}},
                "source",
            )
            existing.close()
            before = (root / "personal" / "profiles.sqlite").read_bytes()
            config = {
                "runtime": {"profile_memory_enabled": False},
                "profile_memory": {
                    "directory": str(root / "personal"),
                    "profile_id": "person",
                },
            }
            with patch(
                "streaming_agent.settings.ProfileMemory",
                side_effect=AssertionError("must not open DB"),
            ):
                store = profile_store(config, root / "fallback")
            self.assertIsInstance(store, DisabledProfileMemory)
            model = Model()
            session = Session(
                "off",
                model,
                Workers(),
                root / "session",
                AgentConfig(profile_memory_enabled=False),
                profiles=store,
            )
            try:
                await session.submit(text="Hello")
                self.assertEqual(session.state()["profile_memory"]["entries"], [])
                self.assertEqual(
                    (root / "personal" / "profiles.sqlite").read_bytes(), before
                )
            finally:
                await session.close()

    async def test_disabled_visual_creates_no_store_and_rejects_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workers = RealWorkers(
                {"runtime": {"visual_memory_enabled": False}}, root / "evidence"
            )
            self.assertFalse((root / "evidence").exists())
            for index, response in enumerate(
                [
                    output(tools=[call("memory_inspect", None, {"frame_ids": ["f0"]})]),
                    output(tools=[call("memory_retrieve", args={"query": "cup"})]),
                    output(tools=[call("keyframe_write", None, {"frame_id": "f0"})]),
                ]
            ):
                session = Session(
                    "off",
                    Model(lambda d, n: response),
                    workers,
                    root / f"session{index}",
                    AgentConfig(
                        visual_memory_enabled=False,
                        profile_memory_enabled=False,
                        max_attempts=1,
                    ),
                )
                try:
                    await session.submit(frame=frame(0))
                    self.assertEqual(session.last_decision["status"], "skipped")
                    self.assertIn("disabled", session.last_decision["error"])
                    self.assertNotIn("summary", session.state())
                    self.assertEqual(session.jobs, {})
                    self.assertFalse((root / "evidence").exists())
                finally:
                    await session.close()
            await workers.close()

    async def test_batch_is_one_turn_and_invalid_batch_has_no_partial_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Model()
            session = Session(
                "batch",
                model,
                Workers(),
                directory,
                AgentConfig(profile_memory_enabled=False),
            )
            try:
                await session.submit(
                    frames=[frame(i) for i in range(16)], video_time=16
                )
                self.assertEqual(len(model.calls), 1)
                self.assertEqual(len(session.prompt.frame_ids()), 16)
                with self.assertRaises(ValueError):
                    await session.submit(frames=[frame(17), frame(20)], video_time=19)
                self.assertEqual(session.video_time, 16)
                self.assertNotIn("f17", session.frame_hashes)
            finally:
                await session.close()

    async def test_disabled_preferences_reject_atomic_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            change = {
                "op": "remember",
                "key": "brief",
                "value": "short",
                "category": "preference",
            }
            session = Session(
                "off",
                Model(lambda d, n: output(preferences=[change])),
                Workers(),
                Path(directory) / "session",
                AgentConfig(profile_memory_enabled=False, max_attempts=1),
            )
            try:
                await session.submit(text="short")
                self.assertEqual(session.last_decision["status"], "skipped")
                self.assertEqual(session.handled_inputs, set())
                self.assertFalse((Path(directory) / "profiles").exists())
            finally:
                await session.close()

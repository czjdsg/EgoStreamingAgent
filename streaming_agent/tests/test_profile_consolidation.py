"""Daily ownership, durable grounding, and both session bootstrap paths."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.consolidated_profile import read_profile
from streaming_agent.daily_recordings import DailyRecording
from streaming_agent.foreground import ForegroundClient
from streaming_agent.gateway import create_app
from streaming_agent.profile_consolidation import consolidate
from streaming_agent.profile_memory import ProfileMemory
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, frame


DAY1, DAY2 = "2026-11-19", "2026-11-20"
TASK = {
    "op": "add", "task_id": "profile-water-plants",
    "text": "Remind me to water the plants during the morning routine.", "mode": "watch_repeat",
}


def entry(key, evidence, text, *, important=False, task=None):
    return {
        "key": key, "kind": "routine", "text": text, "important": important,
        "evidence_ids": [evidence], "startup_task": task,
    }


def frames(work):
    return [json.loads(line) for line in (work / "frame_index.jsonl").read_text().splitlines()]


def reviewed_patch(work, upsert, retire=()):
    manifest = json.loads((work / "recording.json").read_text())
    return {"retire": list(retire), "upsert": upsert,
            "reviewed_files": manifest["memory_files"] + manifest["observation_files"]}


class ProfileConsolidationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = {"runtime": {
            "input_buffer_frames": 1, "context_frame_budget": 2, "observation_interval": 0,
            "hierarchical_memory_enabled": True, "real_time_enabled": True,
        }}

    async def record(self, day, model=None):
        model = model or Model(lambda *_: {})
        async with TestClient(TestServer(create_app(
            self.settings, self.root, foreground=model, recording_day=day,
        ))) as client:
            for t in range(2):
                response = await client.post("/fh/step", json={
                    "session_id": "camera", "video_time": t, "frame_id": f"f{t}",
                    "image": frame(t).image, "captured_at": f"{day}T08:00:0{t}+08:00",
                    "wait_for_workers": True,
                })
                self.assertEqual(response.status, 200, await response.text())
                self.assertEqual((await response.json())["decision"]["status"], "ok")
            daily = self.root / "daily" / day
            (daily / "videos" / "clip.mp4").write_bytes(b"disposable raw video")
            (daily / "memory" / "notes.txt").write_text("Supplementary memory record.")
            with self.assertRaisesRegex(ValueError, "in use"):
                consolidate(self.root, day, self.settings, extract=self.fail_if_called)
        return model

    def fail_if_called(self, *_):
        self.fail("Codex should not be called")

    def first_patch(self, work, _):
        manifest = json.loads((work / "recording.json").read_text())
        self.assertIn("memory/am_activities.jsonl", manifest["memory_files"])
        self.assertIn("memory_files/notes.txt", manifest["memory_files"])
        self.assertTrue((work / "memory/am_activities.jsonl").read_text().strip())
        first, second = frames(work)
        self.assertTrue(first["time"].startswith(DAY1))
        self.assertTrue((work / first["path"]).is_file())
        return reviewed_patch(work, [
            entry("quiet-morning", first["evidence_id"], "Likes a quiet morning.", important=True),
            entry("plant-care", second["evidence_id"], "Wants regular plant-care reminders.", task=TASK),
        ])

    async def test_two_days_publish_and_load_both_paths_on_first_foreground_request(self):
        await self.record(DAY1)
        profile = consolidate(self.root, DAY1, self.settings, extract=self.first_patch)
        self.assertFalse((self.root / "daily" / DAY1).exists())
        self.assertIn(TASK["task_id"], profile.read_text(encoding="utf-8"))
        self.assertTrue(list((profile.parent / "evidence").glob("*.png")))

        bodies = []
        foreground = ForegroundClient({"base_url": "http://mock", "model": "fixture"})
        await foreground.chat.http.client.aclose()
        async def respond(request):
            body = json.loads(request.content)
            bodies.append(body)
            latest = json.loads(body["messages"][-1]["content"][0]["text"])
            reply = {"records": [{"id": "activity_1", "activity": "I check plants"}]} if "review_range" in latest else {}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})
        foreground.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            await self.record(DAY2, foreground)
        finally:
            await foreground.close()
        first_system = bodies[0]["messages"][0]["content"]
        self.assertIn("Likes a quiet morning.", first_system)
        self.assertNotIn("Wants regular plant-care reminders.", first_system)
        first_user = json.loads(bodies[0]["messages"][-1]["content"][0]["text"])
        self.assertEqual(first_user["tasks"][0]["id"], TASK["task_id"])
        self.assertEqual(first_user["tasks"][0]["status"], "active")

        def second_patch(work, _):
            before = json.loads((work / "prior_profile.json").read_text())
            self.assertEqual(before["plant-care"]["startup_task"], TASK)
            self.assertTrue((work / "prior_frame_index.jsonl").read_text().strip())
            changed = entry("quiet-morning", frames(work)[0]["evidence_id"], "Likes quiet before breakfast.",
                            important=True)
            changed["evidence_ids"].extend(before["quiet-morning"]["evidence_ids"])
            return reviewed_patch(work, [changed])
        self.assertEqual(consolidate(self.root, DAY2, self.settings, extract=second_patch), profile)
        state = read_profile(profile, "local-user")
        self.assertEqual(set(state["days"]), {DAY1, DAY2})
        self.assertEqual(state["entries"]["plant-care"]["startup_task"], TASK)
        self.assertEqual({frame["day"] for frame in state["frames"].values()}, {DAY1, DAY2})
        self.assertFalse((self.root / "daily" / DAY2).exists())

    async def test_bad_grounding_or_task_keeps_recording_and_published_profile(self):
        await self.record(DAY1)
        def bad_patch(work, _):
            return reviewed_patch(work, [entry("invalid", "unknown-frame", "An unsupported claim.")])
        with self.assertRaisesRegex(ValueError, "frame indexes"):
            consolidate(self.root, DAY1, self.settings, extract=bad_patch)
        def bad_task(work, _):
            task = {**TASK, "op": "cancel"}
            return reviewed_patch(work, [
                entry("invalid", frames(work)[0]["evidence_id"], "A malformed registration.", task=task),
            ])
        with self.assertRaises(ValueError):
            consolidate(self.root, DAY1, self.settings, extract=bad_task)
        with self.assertRaisesRegex(ValueError, "reviewing every"):
            consolidate(self.root, DAY1, self.settings,
                        extract=lambda *_: {"retire": [], "upsert": [], "reviewed_files": []})
        day = self.root / "daily" / DAY1
        self.assertTrue((day / "videos" / "clip.mp4").is_file())
        self.assertTrue((day / "memory" / "evidence.sqlite").is_file())
        store = ProfileMemory(self.root / "profiles")
        try:
            self.assertFalse(store.consolidated_path.exists())
        finally:
            store.close()

    async def test_retries_cleanup_after_publication_without_second_extraction(self):
        await self.record(DAY1)
        with patch.object(DailyRecording, "remove_published", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                consolidate(self.root, DAY1, self.settings, extract=self.first_patch)
        profile = consolidate(self.root, DAY1, self.settings, extract=self.fail_if_called)
        self.assertIn(DAY1, read_profile(profile, "local-user")["days"])
        self.assertFalse((self.root / "daily" / DAY1).exists())

    async def test_checkpoint_keeps_original_bootstrap_after_profile_update(self):
        await self.record(DAY1)
        profile = consolidate(self.root, DAY1, self.settings, extract=self.first_patch)
        cfg = AgentConfig(**self.settings["runtime"])
        store = ProfileMemory(self.root / "profiles")
        workers = Workers(self.settings, self.root / "resume-evidence")
        sessions = []
        try:
            session = Session("saved", Model(), workers, self.root / "initial", cfg, profiles=store)
            sessions.append(session)
            pointer = self.root / "checkpoint" / "last.json"
            await session.save_checkpoint(pointer)
            await self.record(DAY2)
            def revised(work, _):
                return reviewed_patch(work, [
                    entry("quiet-morning", frames(work)[0]["evidence_id"], "Likes music in the morning.",
                          important=True),
                ], retire=["plant-care"])
            self.assertEqual(consolidate(self.root, DAY2, self.settings, extract=revised), profile)
            resumed = Session("saved", Model(), workers, self.root / "reopened", cfg, profiles=store)
            sessions.append(resumed)
            self.assertNotEqual(resumed.system_settings, session.system_settings)
            resumed.restore_checkpoint(pointer)
            self.assertEqual(resumed.system_settings, session.system_settings)
            self.assertEqual(resumed.instructions[TASK["task_id"]]["status"], "active")
        finally:
            for session in sessions:
                await session.close()
            await workers.close()
            store.close()

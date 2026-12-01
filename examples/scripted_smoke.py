"""No-model protocol smoke test. All replies are explicitly SCRIPTED fixtures."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streaming_agent.agent_context import AgentConfig
from streaming_agent.answer_selection import first_submission
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers


class ScriptedForeground:
    calls = 0

    async def act(self, messages):
        self.calls += 1
        if self.calls == 1:
            return {"speech": {"text": "SCRIPTED_OK", "focus": ["Smoke1"]}, "tasks": [
                {"op": "add", "task_id": "Smoke1", "text": "Return SCRIPTED_OK", "mode": "question"},
                {"op": "terminate", "task_id": "Smoke1"},
            ]}
        return {}


async def main():
    with tempfile.TemporaryDirectory(prefix="ego-streaming-smoke-") as directory:
        cfg = AgentConfig(visual_memory_enabled=False, profile_memory_enabled=False,
                          observation_interval=0, max_attempts=1)
        workers = Workers({"runtime": vars(cfg)}, Path(directory) / "memory")
        model = ScriptedForeground()
        session = Session("scripted-smoke", model, workers, Path(directory) / "trace", cfg)
        try:
            await session.submit(text="Return SCRIPTED_OK", video_time=0, request_id="smoke-input")
            assert await session.wait_idle(), "Session did not settle"
            assert first_submission(session) is None, "No answer is submitted before delivery"
            ready = [j for j in session.jobs.values() if j["kind"] == "answer" and j["status"] == "ready"]
            assert len(ready) == 1
            await session.acknowledge(ready[0]["id"])
            assert await session.wait_idle()
            submission = first_submission(session)
            assert submission["text"] == "SCRIPTED_OK"
            assert session.instructions["Smoke1"]["status"] == "completed"
            print(json.dumps({"ok": True, "kind": "SCRIPTED protocol fixture, not model quality",
                "model_service_calls": 0, "task_id": "Smoke1", "submitted_text": submission["text"],
                "completion_after_delivery": True}))
        finally:
            await session.close()
            await workers.close()


if __name__ == "__main__":
    asyncio.run(main())

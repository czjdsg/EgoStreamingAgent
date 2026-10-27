"""Check the actual serialized HTTP messages across mutable execution state."""

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from .fixtures_react import Workers, add, call, frame, latest_data, output, say


class CachePrefixTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        self.temp.cleanup()

    def session(self, client, **settings):
        session = Session(
            "cache",
            client,
            Workers(),
            Path(self.temp.name) / "trace",
            AgentConfig(
                observation_interval=0, profile_memory_enabled=False, **settings
            ),
        )
        self.sessions.append(session)
        return session

    async def check_state_updates(self, mode):
        root = Path(self.temp.name) / mode
        root.mkdir()
        (root / "image-url").write_text("https://images.example/fixed-pool")
        client = ForegroundClient(
            {
                "base_url": "https://model.invalid/v1",
                "model": "test",
                "image_transport": mode,
                "image_publish_dir": str(root / "images"),
                "image_url_base_file": str(root / "image-url"),
            }
        )
        await client.chat.http.client.aclose()
        requests, sampled = [], []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            data = latest_data(body["messages"])
            new_input = next(
                (u for u in data["user_inputs"] if not u["processed"]), None
            )
            result = output()
            if new_input:
                text = new_input["text"]
                if text == "Question":
                    result = output(
                        tasks=[add(mode="watch_until_cancel")],
                        speech=say("Registered"),
                    )
                elif text == "Another question":
                    result = output(
                        tasks=[add("T2", text, source=new_input["id"], quote=text)],
                        speech=say("Second answer", tids=["T2"], complete=["T2"]),
                    )
                elif text == "Watch bottle instead":
                    result = output(
                        tasks=[
                            {
                                "op": "update",
                                "task_id": "T1",
                                "text": text,
                                "mode": "watch_until_cancel",
                            }
                        ]
                    )
                elif text == "Cancel":
                    result = output(
                        tasks=[
                            {
                                "op": "cancel",
                                "task_id": "T1",
                            }
                        ]
                    )
            if data["observation_cutoff"] == 4 and data["event"] == "frame":
                result["tools"] = [call("memory_retrieve", None, {"query": "bottle"})]
            self.assertNotIn("scene_memory", data)
            self.assertNotIn("schema_version", data)
            # Deliberate formatting/Unicode would expose reserialization of outputs.
            raw = json.dumps(result, indent=3, ensure_ascii=False) + "\n"
            sampled.append(raw)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": raw},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        client.chat.http.client = httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        )
        session = self.session(client)
        try:
            await session.submit(text="Question", frame=frame(0))
            await session.acknowledge("reply_1")
            await session.submit(text="Another question", frame=frame(1))
            await session.acknowledge("reply_2")
            await session.submit(text="Watch bottle instead", frame=frame(2))
            self.assertEqual(session.instructions["T1"]["revision"], 2)
            await session.submit(text="Cancel", frame=frame(3))
            await session.submit(frame=frame(4))
            await session.wait_idle()
            await session.submit(frame=frame(5))
            self.assertEqual(session.last_decision["status"], "ok")
            self.assertEqual(session.instructions["T1"]["status"], "cancelled")
            self.assertEqual(session.instructions["T2"]["status"], "completed")
            self.assertEqual(session.jobs["tool_1"]["status"], "completed")
            self.assertEqual(session.model_calls["compaction"], 0)
            for i in range(1, len(requests)):
                expected = requests[i - 1]["messages"] + [
                    {"role": "assistant", "content": sampled[i - 1]}
                ]
                # Compare serialized bytes, not only parsed message equivalence.
                self.assertEqual(
                    json.dumps(
                        requests[i]["messages"][: len(expected)], ensure_ascii=False
                    ).encode(),
                    json.dumps(expected, ensure_ascii=False).encode(),
                )
                self.assertEqual(
                    {k: v for k, v in requests[i].items() if k != "messages"},
                    {k: v for k, v in requests[0].items() if k != "messages"},
                )
            current = latest_data(requests[-1]["messages"])
            self.assertEqual(current["tasks"], [])
            self.assertEqual(len(current["terminal_tasks"]), 2)
            self.assertIn("tool_1", [j["id"] for j in current["jobs"]])
            self.assertNotIn("scene_memory", current)
            images = [
                b["image_url"]["url"]
                for m in requests[-1]["messages"]
                if isinstance(m["content"], list)
                for b in m["content"]
                if b["type"] == "image_url"
            ]
            self.assertEqual(len(images), 6)
            self.assertTrue(
                all(
                    url.startswith("https://" if mode == "url" else "data:")
                    for url in images
                )
            )
        finally:
            await client.close()

    async def test_url_prefix_survives_task_delivery_and_tool_updates(self):
        await self.check_state_updates("url")

    async def test_base64_prefix_survives_task_delivery_and_tool_updates(self):
        await self.check_state_updates("base64")

    async def test_full_compaction_resets_images_and_keeps_new_prefix_stable(self):
        root = Path(self.temp.name)
        (root / "image-url").write_text("https://images.example/fixed-pool")
        client = ForegroundClient(
            {
                "base_url": "https://model.invalid/v1",
                "model": "test",
                "image_transport": "url",
                "image_publish_dir": str(root / "images"),
                "image_url_base_file": str(root / "image-url"),
            }
        )
        await client.chat.http.client.aclose()
        normal, compactions, image_counts = [], [], []
        sampled = json.dumps(output(), indent=3) + "\n"
        last_kind = None

        def images(messages):
            return [
                b
                for m in messages
                if isinstance(m["content"], list)
                for b in m["content"]
                if b["type"] == "image_url"
            ]

        def respond(request):
            nonlocal last_kind
            body = json.loads(request.content)
            messages = body["messages"]
            data = json.loads(messages[-1]["content"][0]["text"])
            compact = data.get("mode") == "context_compaction"
            if compact or normal and last_kind == "normal":
                expected = normal[-1]["messages"] + [
                    {"role": "assistant", "content": sampled}
                ]
                self.assertEqual(messages[: len(expected)], expected)
            if compact:
                compactions.append(body)
                self.assertEqual(len(images(messages)), 64)
                if len(compactions) > 1:
                    previous = json.loads(messages[1]["content"])["context_checkpoint"]
                    self.assertEqual(previous["version"], len(compactions) - 1)
                result = {
                    "summary": f"SCRIPTED checkpoint {len(compactions)}",
                    "continuation": {
                        key: []
                        for key in (
                            "goals_and_constraints",
                            "progress_and_decisions",
                            "next_steps",
                            "open_questions",
                            "evidence_and_uncertainty",
                        )
                    },
                }
                raw = json.dumps(result)
            else:
                if last_kind == "compact":
                    # Fixed system, new checkpoint, and ONLY the new observation.
                    self.assertEqual(len(messages), 3)
                    checkpoint = json.loads(messages[1]["content"])[
                        "context_checkpoint"
                    ]
                    self.assertEqual(checkpoint["compacted_turns"], 4)
                    self.assertEqual(checkpoint["version"], len(compactions))
                normal.append(body)
                image_counts.append(len(images(messages)))
                raw = sampled
            last_kind = "compact" if compact else "normal"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": raw},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        client.chat.http.client = httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        )
        session = self.session(client, context_frame_budget=64)
        try:
            for start in range(0, 208, 16):
                await session.submit(
                    frames=[frame(t) for t in range(start, start + 16)]
                )
                self.assertEqual(session.last_decision["status"], "ok")
            self.assertEqual(image_counts, [16, 32, 48, 64] * 3 + [16])
            events = [
                e for e in session.trace.events if e["event"] == "context_compacted"
            ]
            self.assertEqual([e["turn_id"] for e in events], ["r5", "r9", "r13"])
            self.assertEqual(len(compactions), 3)
            self.assertNotIn("summary", session.state())
            self.assertEqual(
                session.prompt.frame_ids(), {f"f{t}" for t in range(192, 208)}
            )
        finally:
            await client.close()

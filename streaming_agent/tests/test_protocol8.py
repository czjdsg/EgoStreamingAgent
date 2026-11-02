"""Public v8 contract and offline execution regressions; no model endpoints."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, validate
from streaming_agent.foreground import AgentOutput
from streaming_agent.memory import EvidenceStore
from streaming_agent.runtime import Session
from .fixtures_react import Model, Workers, frame, output, add, say
from .fixtures_incremental_input import observation


class SchemaTests(unittest.TestCase):
    def test_misplaced_action_list_is_moved_without_guessing_or_dropping_conflicts(
        self,
    ):
        original = {
            "speech": {
                "text": "Answer",
                "tasks": [{"op": "terminate", "task_id": "T2"}],
            }
        }
        parsed = validate(original)
        self.assertEqual(parsed["tasks"], [{"op": "terminate", "task_id": "T2"}])
        self.assertEqual(parsed["speech"], "Answer")
        self.assertIn("tasks", original["speech"])
        with self.assertRaises(ContractError):
            validate({**original, "tasks": []})

    def test_reject_model_bookkeeping_and_inspect_boxes(self):
        bad = [
            output(tasks=[{k:v for k,v in add().items() if k!="task_id"}]),
            output(tasks=[{"op": "trigger", "task_id": "T1", "revision": 1}]),
            output(tasks=[{**add(), "source_input_id": "u1"}]),
            output(tasks=[{**add(), "source_quote": "Question"}]),
            {"speech": {"text": "A", "task_ids": ["T1"]}},
            {"speech": {"text": "A", "complete_task_ids": ["T1"]}},
            output(
                tools=[
                    {
                        "name": "delegate",
                        "task_id": "T1",
                        "arguments": {"instruction": "Do it"},
                    }
                ]
            ),
            output(
                tools=[
                    {
                        "name": "delegate",
                        "depends_on": [],
                        "arguments": {"instruction": "Do it"},
                    }
                ]
            ),
            output(
                tools=[
                    {
                        "name": "memory_inspect",
                        "arguments": {
                            "frame_ids": ["f0"],
                            "bbox_1000": [0, 0, 500, 500],
                        },
                    }
                ]
            ),
        ]
        # A new task must explicitly declare its identity.
        bad[0] = {
            "speech": {"text": ""},
            "tasks": [{k:v for k,v in add().items() if k!="task_id"}],
        }
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ContractError):
                validate(value)

    def test_minimal_valid_calls(self):
        for tool in [
            {
                "name": "delegate",
                "arguments": {"task_id": "T1", "instruction": "Investigate"},
            },
            {"name": "memory_inspect", "arguments": {"frame_ids": ["f0"]}},
            {
                "name": "image_crop",
                "arguments": {"frame_id": "f0", "bbox_1000": [0, 0, 500, 500]},
            },
        ]:
            validate(output(tools=[tool]))


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        self.temp.cleanup()

    def session(self, callback, workers=None, **config):
        s = Session(
            f"v8_{len(self.sessions)}",
            Model(callback),
            workers or Workers(),
            Path(self.temp.name) / str(len(self.sessions)),
            AgentConfig(observation_interval=0, profile_memory_enabled=False, **config),
        )
        self.sessions.append(s)
        return s

    async def test_final_does_not_complete_without_task_termination(self):
        s = self.session(
            lambda d, n: output(tasks=[add()] if n == 1 else [], speech=say())
        )
        await s.submit(text="Question", frame=frame(0))
        await s.acknowledge("reply_1")
        self.assertEqual(s.instructions["T1"]["status"], "active")
        self.assertNotIn("task_ids", s.last_decision["output"]["speech"])

    @unittest.skip('Retired trigger/rearm action or armed-event lifecycle; v30 ongoing tasks speak/use tools directly.')
    async def test_question_trigger_reuses_automatic_event_without_retry(self):
        s = self.session(
            lambda d, n: output(
                tasks=[add(), {"op": "trigger"}, {"op": "terminate", "task_id": "T1"}], speech=say()
            ),
            max_attempts=1,
        )
        await s.submit(text="Question", frame=frame(0))
        self.assertEqual(s.last_decision["status"], "ok")
        self.assertEqual(s.model_calls["foreground"], 1)
        self.assertEqual(s.instructions["T1"]["pending"]["video_time"], 0)
        await s.acknowledge("reply_1")
        self.assertEqual(s.instructions["T1"]["status"], "completed")

    async def test_add_and_terminate_with_explicit_id_waits_for_delivery(self):
        raw = '{"speech":{"text":"Answer"},"tasks":[{"op":"add","task_id":"T1","text":"Question","mode":"question"},{"op":"terminate","task_id":"T1"}]}'
        s = self.session(lambda d, n: AgentOutput(json.loads(raw), raw))
        await s.submit(text="Question", frame=frame(0))
        self.assertEqual(s.instructions["T1"]["status"], "active")
        self.assertEqual(s.instructions["T1"]["source_input_id"], "u1")
        self.assertEqual(s.prompt.messages()[-1]["content"], raw)
        await s.acknowledge("reply_1")
        self.assertEqual(s.instructions["T1"]["status"], "completed")

    async def test_failed_delivery_does_not_terminate(self):
        def respond(d, n):
            if n > 1:
                return output()
            return output(tasks=[add(), {"op": "terminate", "task_id": "T1"}], speech=say())

        s = self.session(respond)
        await s.submit(text="Question")
        await s.acknowledge("reply_1", delivered=False)
        await s.wait_idle()
        self.assertEqual(s.instructions["T1"]["status"], "active")

    @unittest.skip('Retired tool-failure veto on silent termination; current task lifecycle is independent of tool success.')
    async def test_failed_tool_arguments_explicitly_defer_silent_termination(self):
        s = self.session(
            lambda d, n: output(
                tasks=[add(), {"op": "terminate", "task_id": "T1"}],
                # Exercise an enabled tool; model keyframe writes are now disabled.
                tools=[{"name": "image_crop", "arguments": {}}],
            )
            if n == 1
            else output()
        )
        await s.submit(text="Question")
        await s.wait_idle()
        self.assertEqual(s.instructions["T1"]["status"], "active")
        self.assertEqual(
            s.jobs["tool_1"]["error_details"]["task_termination_deferred"], ["T1"]
        )
        self.assertEqual(s.workers.calls, [])

    @unittest.skip('Retired trigger/rearm action or armed-event lifecycle; v30 ongoing tasks speak/use tools directly.')
    async def test_update_then_trigger_uses_internal_current_revision(self):
        def respond(d, n):
            if n == 1:
                return output(tasks=[add(text="First", mode="guidance")])
            return output(
                tasks=[
                    {
                        "op": "update",
                        "task_id": "T1",
                        "text": "Second",
                        "mode": "guidance",
                    },
                    {"op": "trigger", "task_id": "T1"},
                ],
                speech=say("Second answer"),
            )

        s = self.session(respond, max_attempts=1)
        await s.submit(text="First", frame=frame(0))
        await s.submit(text="Second", frame=frame(1))
        self.assertEqual(s.last_decision["status"], "ok")
        self.assertEqual(s.instructions["T1"]["revision"], 2)
        self.assertEqual(s.instructions["T1"]["source_input_id"], "u2")
        self.assertEqual(s.jobs["reply_1"]["task_revisions"], {"T1": 2})
        self.assertNotIn("revision", json.dumps(observation(s.foreground.calls[-1])))

    async def test_declared_ids_are_not_echoed_or_rewritten_in_the_prefix(self):
        s = self.session(
            lambda d, n: output(
                tasks=[add(text="Watch", mode="guidance")] if n == 1 else []
            )
        )
        await s.submit(text="Watch", frame=frame(0))
        first = copy.deepcopy(s.prompt.messages())
        await s.submit(frame=frame(1))
        delta = observation(s.foreground.calls[-1])
        self.assertNotIn("tasks",delta)
        # Runtime adds a stable session-settings system message before this prefix.
        self.assertEqual(s.foreground.calls[-1][1 : 1 + len(first)], first)
        self.assertEqual(json.loads(first[-1]["content"])["tasks"][0]["task_id"],"T1")

    @unittest.skip('Retired mandatory-focus rule; v30 allows standalone speech when task scope is ambiguous.')
    async def test_ambiguous_multi_task_reply_requires_focus(self):
        def respond(d, n):
            if n == 1:
                return output(
                    tasks=[
                        add(text="One", mode="guidance"),
                        add("T2", text="Two", mode="guidance"),
                    ]
                )
            if n == 2:
                return output(speech=say("ambiguous"))
            return output(
                tasks=[{"op": "focus", "task_id": "T2"}],
                speech=say("For two"),
            )

        s = self.session(respond, max_attempts=2)
        await s.submit(text="Watch One and Two")
        await s.submit(frame=frame(1))
        self.assertEqual(s.jobs["reply_1"]["task_revisions"], {"T2": 1})
        self.assertEqual(
            len([e for e in s.trace.events if e["event"] == "protocol_error"]), 1
        )

    @unittest.skip('Retired trigger/rearm action or armed-event lifecycle; v30 ongoing tasks speak/use tools directly.')
    async def test_tools_then_silent_watch_can_advance_cutoff(self):
        def respond(d, n):
            if n == 1:
                return output(
                    tasks=[add(mode="guidance"), {"op": "trigger"}],
                    tools=[{"name": "memory_retrieve", "arguments": {"query": "cup"}}],
                )
            if n == 2:
                return output()
            return output(
                tasks=[{"op": "trigger", "task_id": "T1"}], speech=say("Now useful")
            )

        s = self.session(respond)
        await s.submit(text="Question", frame=frame(0))
        await s.wait_idle()
        self.assertIsNone(s.instructions["T1"]["pending"])
        await s.submit(frame=frame(5))
        self.assertEqual(s.last_decision["status"], "ok")
        self.assertEqual(s.jobs["reply_1"]["video_time"], 5)

    async def test_crop_is_local_visible_only_and_memory_independent(self):
        def respond(d, n):
            return output(
                tools=[
                    {
                        "name": "image_crop",
                        "arguments": {
                            "frame_id": "f0",
                            "bbox_1000": [0, 0, 1000, 1000],
                        },
                    }
                ]
                if n == 1
                else []
            )

        workers = Workers()
        s = self.session(respond, workers, visual_memory_enabled=False)
        await s.submit(frame=frame(0))
        await s.wait_idle()
        crop = s.jobs["tool_1"]["result"]["frames"][0]
        self.assertEqual(crop["source_frame_id"], "f0")
        self.assertEqual(workers.calls, [])
        invalid = self.session(respond, max_attempts=1)
        await invalid.submit(frame=frame(1))
        self.assertEqual(invalid.last_decision["status"], "skipped")
        self.assertEqual(invalid.jobs, {})

    async def test_inspect_store_survives_history_reset_and_returns_full_frame(self):
        memory = EvidenceStore(Path(self.temp.name) / "store")
        try:
            saved = await memory.write(
                "stream",
                arguments={"frame_id": "f0", "event": {"text": "Cup placed"}},
                frames=[frame(0).to_dict()],
                cutoff=0,
            )
            # Retrieval after all prompt images disappear still uses durable storage.
            result = await memory.search(
                "stream", cutoff=10, arguments={"query": "Cup"}, frames=[]
            )
            self.assertEqual(result["events"][0]["event_id"], saved["event_id"])
            inspected = await memory.inspect(
                "stream", {"frame_ids": ["f0"]}, 10, frames=[]
            )
            self.assertEqual(inspected["frames"][0]["id"], "f0")
            self.assertNotIn("bbox_1000", inspected["frames"][0])
        finally:
            await memory.close()

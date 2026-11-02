"""Speech carries content; explicit task actions own lifecycle and delivery effects."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, validate, PROTOCOL_VERSION
from streaming_agent.runtime import Session
from .fixtures_react import Model, Workers, add, call, frame, output, say, until


class SpeechContractTests(unittest.TestCase):
    def test_text_only_optional_speech_and_old_labels_rejected(self):
        self.assertEqual(validate({})["speech"], "")
        self.assertEqual(
            validate({"speech": "hello"})["speech"], "hello"
        )
        for kind in ("silent", "final", "progress", "clarify"):
            with self.subTest(kind=kind), self.assertRaises(ContractError):
                validate({"speech": {"kind": kind, "text": "hello"}})
        for value in (None, {}, {"text": 12}):
            with self.subTest(value=value), self.assertRaises(ContractError):
                validate({"speech": value})


class SpeechLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        self.temp.cleanup()

    def session(self, respond, workers=None):
        model = Model(respond)
        session = Session(
            str(len(self.sessions)),
            model,
            workers or Workers(),
            Path(self.temp.name) / str(len(self.sessions)),
            AgentConfig(observation_interval=0, profile_memory_enabled=False),
        )
        self.sessions.append(session)
        return session, model

    async def test_words_do_not_complete_or_pause_a_question(self):
        for text in ("All done.", "Which cup do you mean?"):
            with self.subTest(text=text):
                session, model = self.session(
                    lambda d, n: output(tasks=[add()], speech=say(text))
                    if n == 1
                    else output()
                )
                await session.submit(text="Question")
                await session.acknowledge("reply_1")
                await session.wait_idle()
                self.assertEqual(session.instructions["T1"]["status"], "active")
                self.assertIsNotNone(session.instructions["T1"]["pending"])
                self.assertNotIn("reply_kind", session.jobs["reply_1"])

    async def test_termination_and_wait_depend_on_ops_not_words(self):
        for operation, status in [
            ("terminate", "completed"),
            ("wait_for_user", "waiting_for_user"),
        ]:
            with self.subTest(operation=operation):
                session, _ = self.session(
                    lambda d, n: output(
                        tasks=[add(), {"op": operation, "task_id": "T1"}], speech=say("Same words")
                    )
                )
                await session.submit(text="Question")
                self.assertEqual(session.instructions["T1"]["status"], "active")
                await session.acknowledge("reply_1")
                self.assertEqual(session.instructions["T1"]["status"], status)
                self.assertIsNone(session.instructions["T1"]["pending"])

    async def test_failed_delivery_does_not_apply_termination(self):
        session, _ = self.session(
            lambda d, n: output(
                tasks=([add()] if n == 1 else []) + [{"op": "terminate", "task_id": "T1"}],
                speech=say("Answer"),
            )
        )
        await session.submit(text="Question")
        await session.acknowledge("reply_1", delivered=False)
        self.assertEqual(session.instructions["T1"]["status"], "active")
        await session.wait_idle()
        self.assertEqual(session.jobs["reply_2"]["status"], "ready")
        await session.acknowledge("reply_2")
        self.assertEqual(session.instructions["T1"]["status"], "completed")

    @unittest.skip('Retired global block on foreground reasoning while speech awaits delivery; v30 can handle new results while a reply is queued.')
    async def test_interim_text_tools_and_delivery_then_answer(self):
        workers = Workers()
        gate = workers.gates["delegate"] = asyncio.Event()

        def respond(data, n):
            if n == 1:
                return output(
                    tasks=[add()], tools=[call()], speech=say("I am checking.")
                )
            return output(
                tasks=[{"op": "terminate", "task_id": "T1"}], speech=say("Evidence-based answer")
            )

        session, model = self.session(respond, workers)
        await session.submit(text="Question", frame=frame(0))
        await until(lambda: session.jobs["tool_1"]["status"] == "running")
        self.assertTrue(
            await session.wait_idle(0.1)
        )  # deliver text while work is running
        gate.set()
        await until(lambda: session.jobs["tool_1"]["status"] == "completed")
        await asyncio.sleep(0.01)
        self.assertEqual(
            len(model.calls), 1
        )  # ready speech precedes tool-result reasoning
        await session.acknowledge("reply_1")
        await session.wait_idle()
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(session.instructions["T1"]["status"], "active")
        self.assertEqual(
            session.jobs["reply_2"]["result"]["text"], "Evidence-based answer"
        )
        await session.acknowledge("reply_2")
        self.assertEqual(session.instructions["T1"]["status"], "completed")
        prefix = model.calls[0] + [session.prompt.turns[0]["messages"][1]]
        self.assertEqual(model.calls[1][: len(prefix)], prefix)
        self.assertNotIn("reply_kind", json.dumps(model.calls[1]))

    @unittest.skip('Retired trigger/rearm action or armed-event lifecycle; v30 ongoing tasks speak/use tools directly.')
    async def test_guidance_keeps_event_during_work_and_rearms_after_delivery(self):
        workers = Workers()
        gate = workers.gates["delegate"] = asyncio.Event()

        def respond(data, n):
            if n == 1:
                return output(
                    tasks=[add(mode="guidance"), {"op": "trigger"}],
                    tools=[call()],
                    speech=say("Checking this step."),
                )
            return output(speech=say("Next step from the result."))

        session, model = self.session(respond, workers)
        await session.submit(text="Help with this activity", frame=frame(0))
        await until(lambda: session.jobs["tool_1"]["status"] == "running")
        await session.acknowledge("reply_1")
        self.assertIsNotNone(session.instructions["T1"]["pending"])
        self.assertFalse(session.instructions["T1"]["armed"])
        gate.set()
        await session.wait_idle()
        self.assertEqual(len(model.calls), 2)
        await session.acknowledge("reply_2")
        self.assertIsNone(session.instructions["T1"]["pending"])
        self.assertTrue(session.instructions["T1"]["armed"])
        self.assertEqual(session.instructions["T1"]["status"], "active")

    async def test_new_user_can_supersede_ready_reply_and_cancel(self):
        session, model = self.session(
            lambda d, n: output(tasks=[add()], speech=say("Answer"))
            if n == 1
            else output(tasks=[{"op": "cancel", "task_id": "T1"}])
        )
        await session.submit(text="Question")
        await session.submit(text="Cancel it")
        self.assertEqual(len(model.calls), 2)
        self.assertIn(session.jobs["reply_1"]["status"], {"superseded", "stale"})
        self.assertEqual(session.instructions["T1"]["status"], "cancelled")
        self.assertEqual(session.receipts, {})

    async def test_silent_wait_and_incompatible_transitions_are_explicit(self):
        session, _ = self.session(
            lambda d, n: output(tasks=[add(), {"op": "wait_for_user"}])
        )
        await session.submit(text="Question")
        self.assertEqual(session.instructions["T1"]["status"], "waiting_for_user")
        self.assertFalse(session.jobs)
        bad, _ = self.session(
            lambda d, n: output(
                tasks=[add(), {"op": "terminate", "task_id": "T1"}, {"op": "wait_for_user"}],
                speech=say("words"),
            )
        )
        await bad.submit(text="Question")
        self.assertEqual(bad.instructions, {})
        self.assertEqual(bad.last_decision["status"], "skipped")

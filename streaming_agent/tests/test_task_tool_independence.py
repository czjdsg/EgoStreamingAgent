"""Task completion/waiting and asynchronous tool execution are independent."""
import asyncio
import copy
from pathlib import Path
import tempfile
import unittest

from streaming_agent.action_binding import bind_actions
from streaming_agent.agent_context import AgentConfig
from streaming_agent.answer_selection import first_submission
from streaming_agent.runtime import Session
from streaming_agent.task_contract import task_repair_state
from .fixtures_activity_overview import observation
from .test_independent_actions import CHOICE, QUESTION
from .fixtures_react import Model, Workers, call, frame, output, until


class TaskToolIndependenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        self.temp.cleanup()

    def make(self, model, workers=None, *, session_id=None):
        ident = 'independent-' + str(len(self.sessions))
        session = Session(session_id or ident, model, workers or Workers(), Path(self.temp.name) / ident,
            AgentConfig(observation_interval=0, max_attempts=1, profile_memory_enabled=False))
        self.sessions.append(session)
        return session

    async def test_new_tools_survive_spoken_and_silent_termination_or_waiting(self):
        for op in ['terminate', 'wait_for_user']:
            for speaking in [False, True]:
                for kind in ['delegate', 'memory_retrieve']:
                    with self.subTest(op=op, speaking=speaking, kind=kind):
                        workers = Workers()
                        gate = workers.gates[kind] = asyncio.Event()
                        tool = call() if kind == 'delegate' else {'name': kind, 'arguments': {'query': 'earlier cup'}}
                        first = output(tasks=[copy.deepcopy(CHOICE), {'op': op, 'task_id': 'T1'}],
                            speech='B' if speaking else '', focus=['T1'] if speaking else [], tools=[tool])
                        model = Model(lambda d, n: copy.deepcopy(first) if n == 1 else output())
                        session = self.make(model, workers)
                        await session.submit(text=QUESTION, frame=frame(0))
                        await until(lambda: session.jobs.get('tool_1', {}).get('status') == 'running')
                        expected = 'completed' if op == 'terminate' else 'waiting_for_user'
                        self.assertEqual(session.instructions['T1']['status'], 'active' if speaking else expected)
                        if speaking:
                            await session.acknowledge('reply_1')
                        self.assertEqual(session.instructions['T1']['status'], expected)
                        self.assertEqual(session.jobs['tool_1']['status'], 'running')
                        self.assertTrue(session._current(session.jobs['tool_1']))
                        gate.set()
                        self.assertTrue(await session.wait_idle())
                        self.assertEqual(session.jobs['tool_1']['status'], 'completed')
                        self.assertEqual(session.instructions['T1']['status'], expected)
                        self.assertEqual(len(model.calls),1,'tool completion must wait for an external observation')
                        await session.submit(frame=frame(1))
                        self.assertTrue(any(j['id'] == 'tool_1' and j.get('status') == 'completed'
                            for messages in model.calls[1:] for j in observation(messages).get('jobs', [])))
                        self.assertFalse(any(e['event'] == 'protocol_error' for e in session.trace.events))
                        submission = first_submission(session)
                        self.assertEqual(submission['text'] if submission else None,
                            'B' if speaking and op == 'terminate' else None)

    async def test_existing_running_tool_does_not_block_completion(self):
        workers = Workers(); gate = workers.gates['delegate'] = asyncio.Event()
        def respond(d, n):
            if n == 1:
                return output(tasks=[copy.deepcopy(CHOICE)], tools=[call()])
            if n == 2:
                return output(speech='B', focus=['T1'], tasks=[{'op': 'terminate', 'task_id': 'T1'}])
            return output()
        model = Model(respond); session = self.make(model, workers)
        await session.submit(text=QUESTION, frame=frame(0))
        await until(lambda: session.jobs['tool_1']['status'] == 'running')
        await session.submit(frame=frame(1))
        await until(lambda: 'reply_1' in session.jobs or bool(session.skipped_turns))
        self.assertIn('reply_1', session.jobs, session.last_decision)
        await session.acknowledge('reply_1')
        self.assertEqual(session.instructions['T1']['status'], 'completed')
        self.assertEqual(session.jobs['tool_1']['status'], 'running')
        gate.set(); await session.wait_idle()
        self.assertEqual(session.jobs['tool_1']['status'], 'completed')

    async def test_original_image_crop_executes_after_termination_delivery(self):
        first = output(tasks=[copy.deepcopy(CHOICE), {'op': 'terminate', 'task_id': 'T1'}], speech='B', focus=['T1'],
            tools=[{'name': 'image_crop', 'arguments': {'frame_id': 'f0', 'bbox_1000': [0, 0, 1000, 1000]}}])
        session = self.make(Model(lambda d, n: copy.deepcopy(first) if n == 1 else output()))
        for _ in range(session.config.background_concurrency):
            await session.slots.acquire()
        try:
            await session.submit(text=QUESTION, frame=frame(0))
            self.assertEqual(session.jobs['tool_1']['status'], 'queued')
            await session.acknowledge('reply_1')
            self.assertEqual(session.instructions['T1']['status'], 'completed')
            self.assertEqual(session.jobs['tool_1']['status'], 'queued')
        finally:
            for _ in range(session.config.background_concurrency):
                session.slots.release()
        await session.wait_idle()
        crop = session.jobs['tool_1']
        self.assertEqual(crop['status'], 'completed')
        self.assertEqual(crop['result']['frames'][0]['source_frame_id'], 'f0')
        self.assertFalse(any(e['event'] == 'protocol_error' for e in session.trace.events))

    async def test_unscoped_tool_for_multiple_tasks_does_not_block_one_task(self):
        workers = Workers(); gate = workers.gates['memory_retrieve'] = asyncio.Event()
        first = output(tasks=[copy.deepcopy(CHOICE), {'op': 'add', 'task_id': 'T2', 'mode': 'question', 'text': 'Another question'},
            {'op': 'terminate', 'task_id': 'T1'}], speech='B', focus=['T1'],
            tools=[{'name': 'memory_retrieve', 'arguments': {'query': 'other evidence'}}])
        model = Model(lambda d, n: copy.deepcopy(first) if n == 1 else output())
        session = self.make(model, workers)
        await session.submit(text=QUESTION + '\nAnother question', frame=frame(0))
        await until(lambda: session.jobs.get('tool_1', {}).get('status') == 'running')
        self.assertIsNone(session.jobs['tool_1']['task_id'])
        await session.acknowledge('reply_1')
        self.assertEqual(session.instructions['T1']['status'], 'completed')
        self.assertEqual(session.instructions['T2']['status'], 'active')
        gate.set(); await session.wait_idle()
        self.assertEqual(session.jobs['tool_1']['status'], 'completed')

    async def test_queued_reply_delivery_remains_consistent_but_asr_does_not_gate_completion(self):
        for pending in ['delivery', 'transcription']:
            with self.subTest(pending=pending):
                first = output(tasks=[copy.deepcopy(CHOICE)], speech='B' if pending == 'delivery' else '',focus=['T1'] if pending == 'delivery' else [])
                session = self.make(Model(lambda d, n: copy.deepcopy(first) if n == 1 else output()))
                await session.submit(text=QUESTION, frame=frame(0))
                data, snapshot, _ = session._build('agenda', 'T1')
                if pending == 'transcription':
                    snapshot['audio_input']['pending'] = ['audio-still-processing']
                bound = bind_actions(session, {'tasks': [{'op': 'terminate', 'task_id': 'T1'}]}, data, snapshot)
                if pending=='delivery':
                    with self.assertRaisesRegex(ValueError, 'reply delivery'):
                        session._prepare(bound, snapshot, data)
                else:
                    prepared=session._prepare(bound, snapshot, data)
                    self.assertEqual(prepared[0]['T1']['status'],'completed')
                self.assertEqual(session.instructions['T1']['status'], 'active')

    async def test_explicit_user_cancel_still_invalidates_associated_work(self):
        workers = Workers(); gate = workers.gates['delegate'] = asyncio.Event()
        session = self.make(Model(lambda d, n: output(tasks=[copy.deepcopy(CHOICE)], tools=[call()]) if n == 1 else output()), workers)
        await session.submit(text=QUESTION, frame=frame(0))
        await until(lambda: session.jobs['tool_1']['status'] == 'running')
        await session.cancel('T1'); gate.set(); await session.wait_idle()
        self.assertEqual(session.jobs['tool_1']['status'], 'stale')
        self.assertEqual(session.instructions['T1']['status'], 'cancelled')

    async def test_closed_task_tool_result_survives_checkpoint_and_can_be_read(self):
        first = output(tasks=[copy.deepcopy(CHOICE), {'op': 'terminate', 'task_id': 'T1'}], speech='B', focus=['T1'], tools=[call()])
        session = self.make(Model(lambda d, n: copy.deepcopy(first) if n == 1 else output()))
        await session.submit(text=QUESTION, frame=frame(0))
        await until(lambda: session.jobs.get('tool_1', {}).get('status') == 'completed')
        await session.acknowledge('reply_1'); await session.wait_idle()
        pointer = Path(self.temp.name) / 'checkpoint/latest.json'
        await session.save_checkpoint(pointer)
        model = Model(lambda d, n: output(tools=[{'name': 'read_result', 'arguments': {'job_id': 'tool_1', 'offset': 0, 'limit': 6000}}]) if n == 1 else output())
        restored = self.make(model, session_id=session.id)
        restored.restore_checkpoint(pointer)
        self.assertTrue(restored._current(restored.jobs['tool_1']))
        await restored.submit(frame=frame(1)); await restored.wait_idle()
        self.assertEqual(restored.instructions['T1']['status'], 'completed')
        self.assertEqual(restored.jobs['tool_2']['status'], 'completed')
        self.assertIn('SCRIPTED tool result', restored.jobs['tool_2']['result']['text'])
        self.assertEqual(restored.workers.calls, [], 'saved delegate result is not executed again')

    def test_repair_offers_task_transitions_while_tool_is_running(self):
        task = {'id': 'T1', 'mode': 'question', 'status': 'active', 'pending': {'video_time': 0}, 'armed': True}
        jobs = [{'id': 'tool_1', 'kind': 'delegate', 'status': 'running', 'task_id': 'T1'}]
        repair = task_repair_state([task], jobs, cutoff=0)
        row = repair['committed_tasks'][0]
        self.assertIn('terminate', row['available_ops'])
        self.assertIn('wait_for_user', row['available_ops'])
        self.assertEqual(row['pending_job_ids'], ['tool_1'])

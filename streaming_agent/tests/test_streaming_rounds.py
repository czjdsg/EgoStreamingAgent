"""Explicit reply scope and asynchronous one-tool-per-input streaming rounds."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from streaming_agent.agent_context import AgentConfig
from streaming_agent.answer_selection import first_submission
from streaming_agent.runtime import HarnessError, Session
from streaming_agent.wearable import settle
from .fixtures_react import Model, Workers, output, frame, add, call, until


class StreamingRoundTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        self.temp.cleanup()

    def session(self, callback, workers=None, **config):
        session = Session('stream', Model(callback), workers or Workers(),
            Path(self.temp.name)/str(len(self.sessions)), AgentConfig(observation_interval=0,
                visual_memory_enabled=False, profile_memory_enabled=False, max_attempts=1, **config))
        self.sessions.append(session)
        return session

    async def test_slow_tool_does_not_block_next_frame_or_auto_loop(self):
        workers = Workers()
        gate = workers.gates['delegate'] = asyncio.Event()
        def respond(data, turn):
            return output(tools=[call()]) if turn==1 else output()
        session = self.session(respond, workers)
        await session.submit(frame=frame(0))
        await asyncio.wait_for(settle(session, None), 0.5)
        await session.submit(frame=frame(1))
        self.assertEqual(len(session.foreground.calls), 2)
        self.assertFalse(gate.is_set())
        gate.set()
        self.assertTrue(await session.wait_idle(1))
        await asyncio.sleep(0.01)
        self.assertEqual(len(session.foreground.calls), 2)
        await session.submit(frame=frame(2))
        self.assertEqual(len(session.foreground.calls), 3)
        self.assertIn('SCRIPTED tool result', json.dumps(session.foreground.calls[-1]))
        self.assertEqual(session.tool_count, 1)

    async def test_scope_is_explicit_including_chat_and_multiple_tasks(self):
        def respond(data, turn):
            if turn==1:
                return output(tasks=[add('T1',mode='guidance')], speech='First task', focus=['T1'])
            if turn==2:
                return output(speech='Just chatting',focus=[])
            return output(tasks=[add('T2',mode='guidance')], speech='Both tasks',focus=['T1','T2'])
        session = self.session(respond)
        for timestamp in range(3):
            await session.submit(frame=frame(timestamp))
            await settle(session,None)
        self.assertEqual(set(session.jobs['reply_1']['task_revisions']), {'T1'})
        self.assertEqual(session.jobs['reply_2']['task_revisions'], {})
        self.assertEqual(set(session.jobs['reply_3']['task_revisions']), {'T1','T2'})
        self.assertEqual(len(session.foreground.calls),3)

    async def test_batch_provenance_is_not_a_formal_answer_to_both_inputs(self):
        entered = asyncio.Event()
        gate = asyncio.Event()
        async def respond(data, turn):
            if turn==1:
                entered.set()
                await gate.wait()
            return output(tasks=[add('Q2',text='2+2'),{'op':'terminate','task_id':'Q2'}],
                          speech='4', focus=['Q2'])
        session = self.session(respond)
        first = asyncio.create_task(session.submit(frame=frame(0),text='1+1'))
        await entered.wait()
        second = asyncio.create_task(session.submit(frame=frame(1),text='2+2'))
        await asyncio.wait_for(asyncio.gather(first,second),2)
        await session.acknowledge('reply_1')
        self.assertIsNone(first_submission(session,{'u1'}))
        self.assertIsNone(first_submission(session,{'u2'}))
        self.assertEqual(first_submission(session,task_ids={'Q2'})['text'],'4')
        self.assertEqual(session.jobs['reply_1']['provenance_input_ids'],['u1','u2'])

    async def test_question_can_continue_on_a_newer_frame(self):
        def respond(data, turn):
            if turn==1:return output(tasks=[add('Q1')])
            return output(speech='A later answer',focus=['Q1'],tasks=[{'op':'terminate','task_id':'Q1'}])
        session = self.session(respond)
        await session.submit(frame=frame(0),text='Question')
        self.assertEqual(len(session.foreground.calls),1)
        await session.submit(frame=frame(1))
        await session.acknowledge('reply_1')
        self.assertEqual(first_submission(session,task_ids={'Q1'})['text'],'A later answer')
        self.assertEqual(session.jobs['reply_1']['delivery_video_time'],1)

    async def test_skipped_output_commits_no_actions(self):
        session = self.session(lambda data, turn:output(tasks=[add('T1')],
            speech='Rejected',focus=['Missing'],tools=[call()]), skip_invalid_turns=True)
        await session.submit(frame=frame(0),text='Question')
        self.assertEqual(session.instructions,{})
        self.assertEqual(session.jobs,{})
        self.assertEqual(session.tool_count,0)
        self.assertEqual(session.last_decision['status'],'skipped')
        self.assertEqual(len(session.skipped_turns),1)

    async def test_two_tools_are_rejected_before_any_dispatch(self):
        session = self.session(lambda data, turn:output(tools=[call(),call()]),skip_invalid_turns=True)
        await session.submit(frame=frame(0))
        self.assertEqual(session.jobs,{})
        self.assertEqual(session.workers.calls,[])
        self.assertEqual(session.last_decision['status'],'skipped')

    async def test_chat_consumes_inputs_without_assigning_task_ownership(self):
        session = self.session(lambda data, turn:output(speech='Hello',focus=[]),
                               max_pending_inputs=1)
        for timestamp in range(3):
            await session.submit(text='Hello',video_time=timestamp)
            await settle(session,None)
        self.assertEqual(session.handled_inputs, {'u1','u2','u3'})
        self.assertEqual(session.instructions,{})
        for job in session.jobs.values():
            self.assertEqual(job['task_revisions'],{})
            self.assertEqual(job['source_input_ids'],[])

    async def test_ipi_persists_a_delivered_reply_before_a_later_error(self):
        from streaming_agent.ipibench import drain
        class Consumer:
            config = SimpleNamespace(max_result_turns=2)
            instructions = {}
            last_decision = None
            calls = 0
            def __init__(self):
                self.jobs = {'reply_1':{'id':'reply_1','kind':'answer','status':'ready',
                    'task_revisions':{},'video_time':2,'result':{'text':'A notification'}}}
            async def wait_idle(self, timeout, *, include_tools=True):
                self.calls += 1
                self.include_tools = include_tools
                if self.calls>1:
                    self.last_decision={'status':'error','error':'Later failure'}
                return True
            async def acknowledge(self, receipt):
                self.jobs[receipt].update(status='delivered',delivery_video_time=5)
        consumer=Consumer()
        persisted=[]
        with self.assertRaises(HarnessError):
            await drain(consumer,None,100,on_delivery=persisted.append)
        self.assertFalse(consumer.include_tools)
        self.assertEqual(len(persisted),1)
        self.assertEqual(persisted[0]['time'],105)
        self.assertEqual(persisted[0]['decision_time'],102)
        self.assertEqual(persisted[0]['text'],'A notification')
        self.assertFalse(persisted[0]['proactive'],'Empty focus is independent chat')

    async def test_ack_resumes_accepted_frames_without_an_extra_tick(self):
        entered=asyncio.Event()
        gate=asyncio.Event()
        async def respond(data, turn):
            if turn==1:return output(speech='Hello',focus=[])
            if turn==2:
                entered.set()
                await gate.wait()
            return output()
        session=self.session(respond)
        await session.submit(frame=frame(0))
        first=asyncio.create_task(session.submit(frame=frame(1)))
        await entered.wait()
        second=asyncio.create_task(session.submit(frame=frame(2)))
        await until(lambda:'f2' in session.frame_hashes)
        await session.acknowledge('reply_1')
        await asyncio.wait_for(asyncio.gather(first,second),1)
        await session.wait_idle(1,include_tools=False)
        self.assertEqual(len(session.foreground.calls),3,
            'One interrupted decision and one decision for the retained frame batch')
        self.assertEqual(session.prompt.frame_ids(),{'f0','f1','f2'})

"""Camera cadence, task isolation and causal window boundaries for record calls."""
import asyncio
from pathlib import Path
import tempfile
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.answer_selection import first_submission
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, frame
from .test_window_memory import observation


def answer(ident='Q1', text='B'):
    return {'speech': text, 'tasks': [
        {'op': 'add', 'task_id': ident, 'mode': 'question', 'text': 'Answer the current user question'},
        {'op': 'terminate', 'task_id': ident}]}


class SeparateMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.resources = []

    async def asyncTearDown(self):
        for session, workers in self.resources:
            await session.close()
            await workers.close()
        self.temp.cleanup()

    def make(self, callback=None, memory=None, *, budget=128, batch=8, attempts=2):
        config = AgentConfig(context_frame_budget=budget, input_buffer_frames=batch,
            observation_interval=0, profile_memory_enabled=False,
            hierarchical_memory_enabled=True, structured_handoff_enabled=True, max_attempts=attempts)
        model = Model(callback or (lambda d,n: {}), memory_callback=memory)
        path = Path(self.temp.name) / str(len(self.resources))
        workers = Workers({'runtime': vars(config)}, path / 'memory')
        session = Session('separate', model, workers, path / 'trace', config)
        self.resources.append((session, workers))
        return session, workers, model

    async def settle(self, session):
        for _ in range(12):
            self.assertTrue(await session.wait_idle(5))
            ready = [j for j in session.jobs.values() if j['kind']=='answer' and j['status']=='ready']
            if not ready:
                return
            for job in ready:
                await session.acknowledge(job['id'])
        self.fail('Scripted delivery did not settle')

    async def test_short_tail_manual_flush_and_final_question_stay_ordinary(self):
        def respond(data, n):
            return answer() if any(not u['processed'] for u in data['user_inputs']) else {}
        session, workers, model = self.make(respond)
        await session.submit(frames=[frame(i) for i in range(8)])
        await self.settle(session)
        await session.submit(frames=[frame(i) for i in range(8,14)], text='How many?',
            video_time=13, flush_memory=True)
        await self.settle(session)
        before = len(model.calls)
        await session.flush_memory()
        self.assertEqual(len(model.calls), before)
        self.assertEqual(model.memory_calls, [])
        self.assertEqual(session.model_calls['memory'], 0)
        self.assertEqual(first_submission(session)['text'], 'B')
        self.assertEqual(len(session.memory_schedule.pending), 14)
        self.assertEqual(workers.memory._snapshot('separate',13)['nodes'], {})
        self.assertTrue(all(not observation(m).get('memory_update') and
            'memory_request' not in observation(m) for m in model.calls))

    async def test_128th_frame_answers_normally_then_writes_once(self):
        def respond(data, n):
            return answer() if any(not u['processed'] for u in data['user_inputs']) else {}
        session, workers, model = self.make(respond)
        for start in range(0,128,8):
            await session.submit(frames=[frame(i) for i in range(start,start+8)],
                text='Current question' if start==120 else None)
            await self.settle(session)
        self.assertEqual(len(model.calls),16)
        self.assertEqual(len(model.memory_calls),1)
        self.assertEqual(session.model_calls,{'foreground':16,'compaction':0,'memory':1})
        self.assertEqual(first_submission(session)['text'],'B')
        self.assertEqual(session.instructions['Q1']['status'],'completed')
        self.assertFalse(observation(model.calls[-1]).get('memory_update'))
        request=observation(model.memory_calls[0])
        self.assertEqual(request['memory_update'],{'from_frame':'f0','through_frame':'f127'})
        self.assertIn('memory_state',request)
        observed={b['frame_id'] for m in model.memory_calls[0] if isinstance(m['content'],list)
            for b in m['content'] if b.get('type')=='image_url'}
        self.assertEqual(observed,{f'f{i}' for i in range(128)})
        self.assertFalse(session.prompt.turns)
        await session.submit(frame=frame(128));await self.settle(session)
        next_input=observation(model.calls[-1])
        self.assertTrue(next_input['resume'])
        self.assertIn('memory_state',next_input)
        self.assertEqual(len(model.memory_calls),1)
        self.assertEqual(len(workers.memory._snapshot('separate',128)['_frame_times']),128)
        self.assertEqual(set(session.memory_schedule.pending),{'f128'})
        self.assertIsNotNone(workers.memory.db.execute(
            'SELECT 1 FROM am_frames WHERE session=? AND frame_id=?',('separate','f128')).fetchone())

    async def test_failed_writer_cannot_discard_or_replay_a_delivered_answer(self):
        def respond(data,n):
            return answer() if any(not u['processed'] for u in data['user_inputs']) else {}
        session, workers, model=self.make(respond,
            lambda d,n:{'memory':[{'id':'activity_1','place':'room','activity':'I read',
                'entities':[{'name':'cup','frame_id':'invented'}]}]},budget=4,batch=1)
        for t in range(4):
            await session.submit(frame=frame(t),text='Question' if t==3 else None)
            await self.settle(session)
        self.assertEqual(len(model.calls),4)
        self.assertEqual(len(model.memory_calls),2)
        self.assertEqual(first_submission(session)['text'],'B')
        self.assertEqual(session.instructions['Q1']['status'],'completed')
        self.assertEqual(len([j for j in session.jobs.values() if j['kind']=='answer']),1)
        self.assertEqual(session.last_decision['status'],'ok')
        self.assertEqual(session.skipped_turns,[])
        self.assertEqual(sum(e['event']=='memory_window_failed' for e in session.trace.events),1)
        self.assertEqual(workers.memory._snapshot('separate',3)['nodes'],{})
        self.assertFalse(session.prompt.turns)
        await session.submit(frame=frame(4));await self.settle(session)
        self.assertEqual(session.last_decision['status'],'ok')

    async def test_writer_task_actions_are_rejected_without_mutating_foreground(self):
        def memory(data,n):
            value={'memory':[{'id':'activity_1','place':'room','activity':'I read'}]}
            if n==1:value.update(speech='Do not deliver this',tasks=[{'op':'terminate','task_id':'wrong'}])
            return value
        session, workers, model=self.make(lambda d,n:answer() if n==2 else {},memory,budget=2,batch=1)
        for t in range(2):
            await session.submit(frame=frame(t),text='Question' if t==1 else None)
            await self.settle(session)
        self.assertEqual(len(model.memory_calls),2)
        self.assertEqual(first_submission(session)['text'],'B')
        self.assertEqual(set(session.instructions),{'Q1'})
        self.assertTrue(any(e['event']=='memory_turn_committed' for e in session.trace.events))

    async def test_retrieved_crop_does_not_advance_camera_cadence(self):
        def respond(data,n):
            if n==1:return {'tasks':[{'op':'add','task_id':'inspect','text':'Inspect image','mode':'question'}],
                'tools':[{'name':'image_crop','arguments':{'frame_id':'f0','bbox_1000':[0,0,1000,1000]}}]}
            if n==2:return {'speech':'Done','tasks':[{'op':'terminate','task_id':'inspect'}]}
            return {}
        session, workers, model=self.make(respond,budget=4,batch=1)
        for t in range(3):
            await session.submit(frame=frame(t),text='Inspect image' if t==0 else None)
            await self.settle(session)
        self.assertEqual(len(session.prompt.frame_ids()),4)
        self.assertEqual(len(session.memory_schedule.pending),3)
        self.assertEqual(model.memory_calls,[])
        await session.submit(frame=frame(3));await self.settle(session)
        self.assertEqual(len(model.memory_calls),1)
        reviewed=observation(model.memory_calls[0])['memory_update']
        self.assertEqual(reviewed,{'from_frame':'f0','through_frame':'f3'})

    async def test_crossing_batch_splits_at_boundary_without_presenting_question_early(self):
        def respond(data,n):
            return answer() if any(not u['processed'] for u in data['user_inputs']) else {}
        session, workers, model=self.make(respond,budget=4,batch=3)
        await session.submit(frames=[frame(i) for i in range(3)]);await self.settle(session)
        await session.submit(frames=[frame(i) for i in range(3,6)],text='Question at 5',video_time=5)
        await self.settle(session)
        self.assertEqual(len(model.calls),3)
        self.assertEqual(len(model.memory_calls),1)
        middle=observation(model.calls[1]);last=observation(model.calls[2])
        self.assertEqual(middle['time'],3)
        self.assertNotIn('user',middle)
        self.assertEqual(last['time'],5)
        self.assertEqual(last['user'][0]['text'],'Question at 5')
        self.assertEqual(set(session.memory_schedule.pending),{'f4','f5'})
        self.assertEqual(first_submission(session)['text'],'B')
        self.assertFalse(any(e['event']=='frame_skipped' for e in session.trace.events))

    async def test_user_steering_does_not_cancel_the_frozen_writer(self):
        started=asyncio.Event();release=asyncio.Event()
        async def memory(data,n):
            started.set();await release.wait()
            return {'memory':[{'id':'activity_1','place':'room','activity':'I read'}]}
        def respond(data,n):
            fresh=[u for u in data['user_inputs'] if not u['processed']]
            return answer('Q'+fresh[-1]['id'][1:]) if fresh else {}
        session, workers, model=self.make(respond,memory,budget=2,batch=1)
        await session.submit(frame=frame(0));await self.settle(session)
        await session.submit(frame=frame(1),text='First')
        await asyncio.wait_for(started.wait(),2)
        await session.acknowledge('reply_1')
        later=asyncio.create_task(session.submit(frame=frame(2),text='Second'))
        try:
            await asyncio.sleep(0)
            self.assertEqual(session.instructions['Q1']['status'],'completed')
            release.set()
            await asyncio.wait_for(later,5)
            await self.settle(session)
        finally:
            release.set()
            if not later.done():later.cancel()
        self.assertEqual(len(model.memory_calls),1)
        self.assertEqual(set(session.instructions),{'Q1','Q2'})
        self.assertTrue(all(t['status']=='completed' for t in session.instructions.values()))
        self.assertFalse(any(e['event']=='memory_window_failed' for e in session.trace.events))

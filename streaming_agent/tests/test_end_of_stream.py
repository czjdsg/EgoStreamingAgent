"""EOF drains one tool per decision and retains the complete final context."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import HarnessError, Session
from streaming_agent.workers import Workers as RealWorkers
from .fixtures_react import Model, Workers, add, call, frame, output, until


def observation(messages):
    return json.loads(next(m for m in reversed(messages) if m['role']=='user')['content'][0]['text'])


class EndOfStreamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []
        self.workers = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        for workers in self.workers:
            await workers.close()
        self.temp.cleanup()

    def make(self, callback=None, *, workers=None, model=None, **config):
        cfg = AgentConfig(observation_interval=0,profile_memory_enabled=False,max_attempts=1,**config)
        path = Path(self.temp.name)/str(len(self.sessions))
        model = model or Model(callback)
        session = Session('eof',model,workers or Workers(),path,cfg)
        self.sessions.append(session)
        return session,model

    async def acknowledge(self, session, seen, remaining):
        self.assertIsNone(remaining)
        for jid,job in list(session.jobs.items()):
            if job['kind']=='answer' and job['status']=='ready' and session._current(job):
                seen.append(job['result']['text'])
                await session.acknowledge(jid)

    async def test_no_tools_means_no_extra_empty_call_or_rotation(self):
        session,model = self.make(lambda d,n:output(speech=f'frame {n}'),context_frame_budget=1,input_buffer_frames=1)
        await session.submit(frame=frame(0))
        await session.acknowledge('reply_1')
        await session.submit(frame=frame(1),end_of_stream=True)
        seen=[]
        result=await session.finish_stream(on_round=lambda remaining:self.acknowledge(session,seen,remaining))
        self.assertEqual(result,{'status':'completed','rounds':0,'video_time':1.0})
        self.assertEqual(seen,['frame 2'])
        self.assertEqual(len(model.calls),2)
        self.assertEqual(model.compacts,[])
        self.assertEqual(session.prompt.frame_ids(),{'f0','f1'})
        self.assertTrue(observation(model.calls[-1])['end_of_stream'])
        self.assertTrue(json.loads(model.calls[-1][0]['content'].split(': ',1)[1])['end_of_stream'])
        self.assertTrue(session.state()['end_of_stream_done'])
        self.assertEqual((await session.finish_stream())['rounds'],0)
        self.assertEqual(len(model.calls),2)

    async def test_tool_chain_is_unbounded_frozen_and_each_reply_is_delivered(self):
        def respond(data,n):
            return output(tasks=[add(mode='guidance')] if n==1 else
                          ([{'op':'terminate','task_id':'T1'}] if n==6 else []),
                          speech=f'update {n}',focus=['T1'],
                          tools=[call(args={'instruction':f'look {n}'})] if n<6 else [])
        session,model=self.make(respond,max_result_turns=1)
        await session.submit(text='Help',frame=frame(9),end_of_stream=True)
        seen=[]
        result=await session.finish_stream(on_round=lambda remaining:self.acknowledge(session,seen,remaining))
        self.assertEqual(result['rounds'],5)
        self.assertEqual(seen,[f'update {n}' for n in range(1,7)])
        self.assertEqual(len(model.calls),6)
        self.assertEqual(session.instructions['T1']['status'],'completed')
        self.assertTrue(all(job['video_time']==9 for job in session.jobs.values()))
        self.assertTrue(all(observation(messages)['time']==9 for messages in model.calls))
        self.assertTrue(all('loop_budget' not in observation(messages) for messages in model.calls))
        self.assertEqual(len(session.workers.calls),5)
        self.assertTrue(all(payload['video_time']==9 for _,payload in session.workers.calls))
        self.assertEqual(session.prompt.consumed_results.keys(),{f'tool_{n}' for n in range(1,6)})

    async def test_finish_can_mark_eof_after_a_normal_frame_without_auto_loop(self):
        session,model=self.make(lambda d,n:output(tools=[call()]) if n==1 else output(speech='done'))
        await session.submit(frame=frame(0))
        await session.wait_idle()
        self.assertEqual(len(model.calls),1)
        self.assertFalse(session.end_of_stream)
        self.assertEqual((await session.finish_stream())['rounds'],1)
        self.assertEqual(len(model.calls),2)
        self.assertTrue(observation(model.calls[1])['end_of_stream'])

    async def test_failed_argument_receipt_can_be_fixed_in_the_tail(self):
        def respond(data,n):
            if n==1:return output(tools=[{'name':'image_crop','arguments':{'frame_id':'f0'}}])
            if n==2:return output(tools=[{'name':'image_crop','arguments':{'frame_id':'f0','bbox_1000':[0,0,1000,1000]}}])
            return output(speech='done')
        session,model=self.make(respond)
        await session.submit(frame=frame(0),end_of_stream=True)
        self.assertEqual(session.jobs['tool_1']['status'],'failed')
        self.assertEqual((await session.finish_stream())['rounds'],2)
        self.assertEqual(session.jobs['tool_2']['status'],'completed')
        error=next(j for j in observation(model.calls[1])['jobs'] if j['id']=='tool_1')
        self.assertEqual(error['status'],'failed')
        self.assertIn('issues',error['error_details'])
        self.assertIn('tool_1',session.prompt.consumed_results)

    async def test_backend_failure_is_consumed_before_model_abandons_tool(self):
        workers=Workers();workers.failures.add('delegate')
        session,model=self.make(lambda d,n:output(tools=[call()]) if n==1 else output(speech='cannot verify'),workers=workers)
        await session.submit(frame=frame(0),end_of_stream=True)
        self.assertEqual((await session.finish_stream())['rounds'],1)
        self.assertEqual(next(j for j in observation(model.calls[1])['jobs'] if j['id']=='tool_1')['status'],'failed')
        self.assertIn('tool_1',session.prompt.consumed_results)

    async def test_invalid_tail_stops_after_delivery_and_does_not_spin(self):
        session,model=self.make(lambda d,n:output(speech='interim',tools=[call()]) if n==1 else {'speech':'legacy'})
        await session.submit(frame=frame(0),end_of_stream=True)
        seen=[]
        with self.assertRaisesRegex(HarnessError,'Invalid JSON contract'):
            await session.finish_stream(on_round=lambda remaining:self.acknowledge(session,seen,remaining))
        self.assertEqual(seen,['interim'])
        self.assertEqual(len(model.calls),2)
        self.assertFalse(session.end_of_stream_done)
        with self.assertRaises(HarnessError):await session.finish_stream()
        self.assertEqual(len(model.calls),2)
        self.assertIsNone(session.prompt.checkpoint)

    async def test_tail_model_error_is_not_reported_as_completion(self):
        def respond(data,n):
            if n==1:return output(tools=[call()])
            raise RuntimeError('model disconnected')
        session,model=self.make(respond)
        await session.submit(frame=frame(0),end_of_stream=True)
        with self.assertRaisesRegex(HarnessError,'model disconnected'):
            await session.finish_stream()
        self.assertFalse(session.end_of_stream_done)
        self.assertEqual(len(model.calls),2)

    async def test_explicit_timeout_is_recoverable_and_none_has_no_deadline(self):
        workers=Workers();gate=workers.gates['delegate']=asyncio.Event()
        session,model=self.make(lambda d,n:output(tools=[call()]) if n==1 else output(),workers=workers)
        await session.submit(frame=frame(0),end_of_stream=True)
        with self.assertRaises(TimeoutError):await session.finish_stream(timeout=0.01)
        self.assertEqual(len(model.calls),1)
        self.assertFalse(session.end_of_stream_done)
        self.assertIn(session.jobs['tool_1']['status'],{'queued','running'})
        gate.set()
        self.assertEqual((await session.finish_stream(timeout=None))['rounds'],1)

    async def test_async_cancellation_is_propagated_without_cancelling_tool(self):
        workers=Workers();gate=workers.gates['delegate']=asyncio.Event()
        session,model=self.make(lambda d,n:output(tools=[call()]) if n==1 else output(),workers=workers)
        await session.submit(frame=frame(0),end_of_stream=True)
        task=asyncio.create_task(session.finish_stream())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertFalse(session.end_of_stream_done)
        self.assertIn(session.jobs['tool_1']['status'],{'queued','running'})
        gate.set()
        self.assertEqual((await session.finish_stream())['status'],'completed')

    async def test_cancelled_worker_during_drain_is_not_completion(self):
        workers=Workers();workers.gates['delegate']=asyncio.Event()
        session,model=self.make(lambda d,n:output(tools=[call()]),workers=workers)
        await session.submit(frame=frame(0),end_of_stream=True)
        await until(lambda:session.jobs['tool_1']['status']=='running')
        drain=asyncio.create_task(session.finish_stream())
        await asyncio.sleep(0)
        session.jobs['tool_1']['future'].cancel()
        with self.assertRaisesRegex(HarnessError,'cancelled'):await drain
        self.assertFalse(session.end_of_stream_done)
        self.assertEqual(len(model.calls),1)

    async def test_eof_rejects_new_inputs_but_preserves_explicit_ticks(self):
        session,model=self.make()
        await session.submit(frame=frame(0),end_of_stream=True,request_id='last')
        await session.submit(frame=frame(0),end_of_stream=True,request_id='last')
        for kwargs in ({'frame':frame(1)},{'text':'new question'},{'video_time':1}):
            with self.subTest(kwargs=kwargs),self.assertRaisesRegex(ValueError,'stream has ended'):
                await session.submit(**kwargs)
        await session.finish_stream()
        await session.submit(video_time=0)
        self.assertFalse(session.end_of_stream_done)
        self.assertTrue(observation(model.calls[-1])['end_of_stream'])
        self.assertEqual((await session.finish_stream())['rounds'],0)
        self.assertEqual(len(model.calls),2)

    async def test_checkpoint_resumes_unconsumed_receipt_and_completed_tail(self):
        session,model=self.make(lambda d,n:output(tools=[call()]))
        await session.submit(frame=frame(0),end_of_stream=True)
        await session.wait_idle()
        path=Path(self.temp.name)/'unfinished/latest.json'
        await session.save_checkpoint(path)
        restored,resumed_model=self.make(lambda d,n:output(speech='restored result'))
        restored.restore_checkpoint(path)
        self.assertTrue(restored.end_of_stream)
        self.assertFalse(restored.end_of_stream_done)
        self.assertEqual((await restored.finish_stream())['rounds'],1)
        self.assertEqual(restored.workers.calls,[])
        await restored.acknowledge('reply_1')
        done=Path(self.temp.name)/'done/latest.json'
        await restored.save_checkpoint(done)
        complete,complete_model=self.make()
        complete.restore_checkpoint(done)
        self.assertTrue(complete.end_of_stream_done)
        self.assertEqual((await complete.finish_stream())['rounds'],0)
        self.assertEqual(complete_model.calls,[])

    async def test_final_full_window_and_tail_never_review_or_rotate(self):
        cfg=AgentConfig(input_buffer_frames=1,context_frame_budget=2,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True,
            profile_memory_enabled=False,observation_interval=0,max_attempts=1)
        workers=RealWorkers({'runtime':vars(cfg)},Path(self.temp.name)/'archive')
        self.workers.append(workers)
        def respond(data,n):
            if n in {2,3}:return output(tools=[{'name':'image_crop','arguments':{
                'frame_id':'f'+str(n-2),'bbox_1000':[0,0,1000,1000]}}])
            return output(speech='complete' if n==4 else '')
        session,model=self.make(respond,workers=workers,input_buffer_frames=1,context_frame_budget=2,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True)
        await session.submit(frame=frame(0))
        with patch.object(session.memory_schedule,'plan',side_effect=AssertionError('EOF must not schedule maintenance')):
            await session.submit(frame=frame(1),end_of_stream=True,flush_memory=True)
            self.assertEqual((await session.finish_stream())['rounds'],2)
        self.assertEqual(len(model.memory_calls),0)
        self.assertEqual(model.compacts,[])
        self.assertIsNone(session.prompt.checkpoint)
        self.assertTrue({'f0','f1'}.issubset(session.prompt.frame_ids()))
        self.assertEqual(set(session.memory_schedule.pending),{'f0','f1'})
        self.assertEqual(workers.memory._snapshot('eof',1)['nodes'],{})
        self.assertEqual({row[0] for row in workers.memory.db.execute(
            'SELECT frame_id FROM am_frames WHERE session=?',('eof',))},{'f0','f1'})
        self.assertFalse(any(e['event'] in {'context_rotated','context_compacted','memory_turn_committed'}
                             for e in session.trace.events))

    async def test_eof_cancels_commit_of_an_already_inflight_window_review(self):
        cfg=AgentConfig(input_buffer_frames=1,context_frame_budget=1,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True,
            profile_memory_enabled=False,observation_interval=0,max_attempts=1)
        workers=RealWorkers({'runtime':vars(cfg)},Path(self.temp.name)/'inflight-window')
        self.workers.append(workers)
        started=asyncio.Event();release=asyncio.Event()
        async def review(data,n):
            started.set()
            await release.wait()
            return {'records':[{'id':'activity_1','place':'room','activity':'I inspect objects'}]}
        model=Model(lambda d,n:output(),memory_callback=review)
        session,_=self.make(model=model,workers=workers,input_buffer_frames=1,context_frame_budget=1,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True)
        await session.submit(frame=frame(0))
        await started.wait()
        final=asyncio.create_task(session.submit(frame=frame(1),end_of_stream=True))
        await until(lambda:session.end_of_stream)
        release.set()
        await final
        self.assertEqual((await session.finish_stream())['rounds'],0)
        self.assertEqual(len(model.memory_calls),1)
        self.assertIsNone(session.prompt.checkpoint)
        self.assertEqual(workers.memory._snapshot('eof',1)['nodes'],{})
        self.assertEqual(session.prompt.frame_ids(),{'f0','f1'})

    async def test_exact_128_frame_final_window_keeps_all_evidence(self):
        cfg=AgentConfig(input_buffer_frames=128,context_frame_budget=128,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True,
            profile_memory_enabled=False,observation_interval=0,max_attempts=1)
        workers=RealWorkers({'runtime':vars(cfg)},Path(self.temp.name)/'full-window')
        self.workers.append(workers)
        session,model=self.make(lambda d,n:output(tools=[{'name':'image_crop','arguments':{
            'frame_id':'f127','bbox_1000':[0,0,1000,1000]}}]) if n==1 else output(),
            workers=workers,input_buffer_frames=128,context_frame_budget=128,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True)
        await session.submit(frames=[frame(t) for t in range(128)],end_of_stream=True)
        self.assertEqual((await session.finish_stream())['rounds'],1)
        self.assertEqual(len(model.memory_calls),0)
        self.assertEqual(model.compacts,[])
        self.assertIsNone(session.prompt.checkpoint)
        self.assertTrue({f'f{t}' for t in range(128)}.issubset(session.prompt.frame_ids()))
        self.assertEqual(len(session.memory_schedule.pending),128)
        self.assertEqual(workers.memory._snapshot('eof',127)['nodes'],{})

    async def test_legacy_hierarchy_rejects_memory_even_empty_and_does_not_retire(self):
        cfg=AgentConfig(hierarchical_memory_enabled=True,memory_on_rotation=False,
            profile_memory_enabled=False,observation_interval=0,max_attempts=1)
        workers=RealWorkers({'runtime':vars(cfg)},Path(self.temp.name)/'legacy-archive')
        self.workers.append(workers)
        session,model=self.make(lambda d,n:{'memory':[]},workers=workers,hierarchical_memory_enabled=True,
            memory_on_rotation=False,memory_update_interval_rounds=1)
        with patch.object(session.memory_schedule,'plan',side_effect=AssertionError('EOF must not schedule maintenance')):
            await session.submit(frame=frame(0),end_of_stream=True)
        self.assertEqual(session.last_decision['status'],'skipped')
        with self.assertRaises(HarnessError):await session.finish_stream()
        self.assertEqual(set(session.memory_schedule.pending),{'f0'})
        self.assertEqual(session.memory_schedule.skipped_frame_ids,set())
        self.assertIsNone(session.prompt.checkpoint)
        self.assertFalse(session.end_of_stream_done)

"""Recover actual history/state and matching database snapshots without tools replay."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.agent_context import AgentConfig
from streaming_agent.checkpoints import load, prepare_save, prompt_digest
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from streaming_agent.egolife import make_plan, run_case
from streaming_agent.types import Frame
from .fixtures_react import Model, Workers as FakeWorkers, add, call, output, say
from .fixtures_required_memory import camera

def initial():
    return {'place':'kitchen','activity':'Wash cup'}


class CheckpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.resources = []

    async def asyncTearDown(self):
        for s, w in self.resources:
            await s.close()
            if isinstance(w, Workers):
                await w.close()
        self.temp.cleanup()

    def make(self, callback, *, config=None, fake=False):
        config = config or AgentConfig(input_buffer_frames=1, context_frame_budget=4,
            memory_update_interval_rounds=2, memory_on_rotation=False, profile_memory_enabled=False,
            hierarchical_memory_enabled=True, structured_handoff_enabled=True, observation_interval=0)
        folder = self.root / str(len(self.resources))
        w = FakeWorkers() if fake else Workers({'runtime': vars(config)}, folder / 'memory')
        m = Model(callback)
        s = Session('s', m, w, folder / 'trace', config)
        self.resources.append((s, w))
        return s, w, m

    async def test_pending_memory_history_identity_and_input_dedup_survive_restore(self):
        def respond(d, n):
            return output(memory=[initial()] if d.get('memory_update') and not d['memory_state']['activity'] else [])
        s, w, m = self.make(respond)
        await s.submit(frame=camera(0), request_id='first')
        before = copy.deepcopy(s.prompt.messages())
        await s.save_checkpoint(self.root / 'cp/latest.json', progress={'next': 1})
        await s.close()
        other, store, model = self.make(respond)
        progress = other.restore_checkpoint(self.root / 'cp/latest.json')
        self.assertEqual(progress, {'next': 1})
        self.assertEqual(other.prompt.messages(), before)
        self.assertEqual(set(other.memory_schedule.pending), {'f0'})
        await other.submit(frame=camera(0), request_id='first')
        self.assertEqual(model.calls, [])
        await other.submit(frame=camera(1), request_id='second')
        await other.wait_idle()
        self.assertEqual(other.last_decision['status'], 'ok', other.last_decision)
        self.assertEqual(model.calls[0][1:1 + len(before)], before)
        self.assertEqual(store.memory.db.execute('SELECT count(*) FROM am_frames').fetchone()[0], 2)
        self.assertEqual(other.memory_schedule.covered_through, 1)
        self.assertEqual(other.turn_count, 2)

    async def test_snapshot_database_does_not_include_later_uncheckpointed_writes(self):
        respond = lambda d, n: output(memory=[initial()] if d.get('memory_update') and not d['memory_state']['activity'] else [])
        s, w, m = self.make(respond)
        for t in range(2):
            await s.submit(frame=camera(t))
        await s.wait_idle()
        await s.save_checkpoint(self.root / 'cp/latest.json')
        original_hash = prompt_digest(s.prompt)
        for t in range(2, 4):
            await s.submit(frame=camera(t))
        await s.wait_idle()
        self.assertEqual(w.memory.db.execute('SELECT count(*) FROM am_frames').fetchone()[0], 4)
        restored, db, _ = self.make(respond)
        restored.restore_checkpoint(self.root / 'cp/latest.json')
        self.assertEqual(prompt_digest(restored.prompt), original_hash)
        self.assertEqual(db.memory.db.execute('SELECT count(*) FROM am_frames').fetchone()[0], 2)
        self.assertEqual(restored.video_time, 1)
        self.assertEqual(restored.workers.memory.recording_state('s', 1)['activity']['label'], 'Wash cup')

    async def test_pending_question_branch_and_completed_tool_restore_without_reexecution(self):
        def respond(d, n):
            return output(tasks=[add()], tools=[call()]) if n == 1 else output()
        cfg = AgentConfig(profile_memory_enabled=False, observation_interval=0)
        s, _, original_model = self.make(respond, config=cfg, fake=True)
        await s.submit(frame=camera(0), text='Question')
        await s.wait_idle()
        self.assertEqual(len(original_model.calls), 1)
        self.assertEqual(s.jobs['tool_1']['status'], 'completed')
        self.assertFalse(any(job['kind'] == 'answer' for job in s.jobs.values()))
        event = s.instructions['T1']['pending']['id']
        before = s.instructions['T1']['pending']['snapshot']['history'].messages()
        await s.save_checkpoint(self.root / 'cp/latest.json')
        restored, workers, m = self.make(lambda d, n: output(speech=say('Verified', complete=['T1'])), config=cfg, fake=True)
        restored.restore_checkpoint(self.root / 'cp/latest.json')
        self.assertEqual(restored.instructions['T1']['pending']['id'], event)
        self.assertEqual(restored.instructions['T1']['pending']['snapshot']['history'].messages(), before)
        self.assertEqual(restored.jobs['tool_1']['status'], 'completed')
        self.assertEqual(workers.calls, [])
        await restored.submit(video_time=0)
        self.assertEqual(restored.jobs['reply_1']['result']['text'], 'Verified')
        await restored.acknowledge('reply_1')
        self.assertEqual(restored.instructions['T1']['status'], 'completed')
        self.assertEqual(workers.calls, [])

    async def test_failed_publication_keeps_previous_committed_checkpoint(self):
        s, _, _ = self.make(lambda d, n: output(memory=[]))
        await s.submit(frame=camera(0))
        pointer = self.root / 'cp/latest.json'
        await s.save_checkpoint(pointer, progress={'next': 1})
        previous = pointer.read_bytes()
        from streaming_agent.checkpoints import write_json
        def fail(path, value):
            if Path(path) == pointer:
                raise OSError('SCRIPTED publication interrupted')
            return write_json(path, value)
        with patch('streaming_agent.checkpoints.write_json', side_effect=fail):
            with self.assertRaises(OSError):
                await s.save_checkpoint(pointer, progress={'next': 2})
        self.assertEqual(pointer.read_bytes(), previous)
        self.assertEqual(load(pointer)[1]['progress'], {'next': 1})

    async def test_corrupt_checkpoint_is_rejected(self):
        s, _, _ = self.make(lambda d, n: output(memory=[]))
        await s.submit(frame=camera(0))
        pointer = self.root / 'cp/latest.json'
        await s.save_checkpoint(pointer)
        folder, _ = load(pointer)
        with (folder / 'state.json').open('a') as stream:
            stream.write('corruption')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load(pointer)

    async def test_inflight_tool_cannot_be_checkpointed_or_replayed(self):
        import asyncio
        cfg = AgentConfig(profile_memory_enabled=False, observation_interval=0)
        s, w, _ = self.make(lambda d, n: output(tasks=[add()], tools=[call()]), config=cfg, fake=True)
        w.gates['delegate'] = asyncio.Event()
        await s.submit(text='Question')
        with self.assertRaisesRegex(ValueError, 'idle'):
            await s.save_checkpoint(self.root / 'cp/latest.json')

    async def test_required_checkpoint_wait_obeys_budget_without_restarting_inference(self):
        import asyncio
        cfg = AgentConfig(profile_memory_enabled=False, observation_interval=0)
        s, w, model = self.make(lambda d, n: output(tasks=[add()], tools=[call()]), config=cfg, fake=True)
        gate = w.gates['delegate'] = asyncio.Event()
        await s.submit(text='Question')
        self.assertFalse(await prepare_save(s))
        with self.assertRaisesRegex(TimeoutError, 'remaining inference budget'):
            await prepare_save(s, wait=True, timeout=.01)
        self.assertFalse(s.jobs['tool_1']['future'].done())
        gate.set()
        self.assertTrue(await prepare_save(s, wait=True, timeout=1))
        await s.save_checkpoint(self.root / 'cp/latest.json')
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(s.jobs['tool_1']['status'], 'completed')

    async def test_egolife_pause_and_resume_decode_only_the_remaining_frames(self):
        loaded = []
        class Source:
            def __init__(self, clips):
                self.verified = set()
            def load(self, steps):
                loaded.extend(x['video_time'] for x in steps)
                return [Frame(x['id'], x['video_time'], camera(int(x['video_time'])).image) for x in steps]
            def close(self):
                pass
        class Client(Model):
            async def close(self):
                pass
        pause = self.root / 'pause.json'
        def first(data, n):
            pause.write_text('{}')
            return output(memory=[initial()])
        def second(data, n):
            memory = {} if data.get('end_of_stream') else {'memory':[]}
            if any(not u['processed'] for u in data['user_inputs']):
                return output(**memory, tasks=[add()], speech=say('B', complete=['T1']))
            return output(**memory)
        question = {'id': 'x', 'query_time': {'date': 'DAY1', 'time': '00000410'},
                    'question': 'Question', 'options': dict(zip('ABCD', ('one', 'two', 'three', 'four')))}
        clips = [{'start_tick': 0, 'end_tick': 120, 'nframes': 120}]
        plan = make_plan(clips, 90, batch=2)
        config = {'foreground': {'model': 'scripted'}, 'runtime': {
            'memory_on_rotation': False,
            'input_buffer_frames': 2, 'context_frame_budget': 4, 'observation_interval': 0,
            'hierarchical_memory_enabled': True, 'structured_handoff_enabled': True,
            'profile_memory_enabled': False}}
        with patch('streaming_agent.egolife.TimelineSource', Source), \
             patch('streaming_agent.egolife.ForegroundClient', return_value=Client(first)):
            _, report = await run_case(question, clips, plan, config, self.root / 'old',
                minimum_free_bytes=0, pause_file=pause)
        self.assertEqual(report['status'], 'paused', report)
        self.assertEqual(loaded, [0, 1])
        self.assertFalse(load(self.root/'old/checkpoints/latest.json')[1]['fields']['end_of_stream'])
        loaded.clear()
        with patch('streaming_agent.egolife.TimelineSource', Source), \
             patch('streaming_agent.egolife.ForegroundClient', return_value=Client(second)):
            prediction, report = await run_case(question, clips, plan, config, self.root / 'new',
                minimum_free_bytes=0, resume_from=self.root / 'old/checkpoints/latest.json')
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual(loaded, [2, 3, 4])
        self.assertEqual(prediction['mcq_answer'], 'B')
        self.assertEqual(report['resumed_observations'], 1)
        self.assertEqual(report['frames_seen'], plan['frame_count'])

    async def test_egolife_final_question_finishes_tool_chain_before_formal_answer(self):
        loaded = []
        class Source:
            def __init__(self, clips):
                self.verified = set()
            def load(self, steps):
                loaded.extend(step['video_time'] for step in steps)
                return [Frame(step['id'],step['video_time'],camera(int(step['video_time'])).image) for step in steps]
            def close(self):
                pass
        class Client(Model):
            async def close(self):
                pass
        class ToolWorkers(FakeWorkers):
            async def close(self):
                pass
        def respond(data,n):
            fresh=next((u for u in data['user_inputs'] if not u['processed']),None)
            if fresh:
                return output(tasks=[add('Q1',text=fresh['text'])],tools=[call(args={'instruction':'First'})])
            results=[job for job in data['jobs'] if job['kind']=='delegate' and job['status']=='completed']
            if len(results)==1:return output(tools=[call(args={'instruction':'Second'})])
            if len(results)==2:return output(speech=say('B',complete=['Q1']))
            return output()
        question={'id':'tail','query_time':{'date':'DAY1','time':'00000410'},
            'question':'Question','options':dict(zip('ABCD',('one','two','three','four')))}
        clips=[{'start_tick':0,'end_tick':120,'nframes':120}]
        plan=make_plan(clips,90,batch=2)
        config={'foreground':{'model':'scripted'},'runtime':{
            'input_buffer_frames':2,'context_frame_budget':8,'observation_interval':0,
            'hierarchical_memory_enabled':False,'structured_handoff_enabled':False,'profile_memory_enabled':False}}
        model,workers=Client(respond),ToolWorkers()
        with patch('streaming_agent.egolife.TimelineSource',Source), \
             patch('streaming_agent.egolife.ForegroundClient',return_value=model), \
             patch('streaming_agent.egolife.Workers',return_value=workers):
            prediction,report=await run_case(question,clips,plan,config,self.root/'tool-tail',
                minimum_free_bytes=0,timeout=None)
        self.assertEqual(report['status'],'completed',report)
        self.assertEqual(prediction['mcq_answer'],'B')
        self.assertEqual(report['tool_tail']['rounds'],2)
        self.assertEqual(len(workers.calls),2)
        self.assertEqual(loaded,[0,1,2,3,4])
        _,checkpoint=load(self.root/'tool-tail/checkpoints/latest.json')
        self.assertTrue(checkpoint['fields']['end_of_stream_done'])
        self.assertEqual(checkpoint['progress']['prediction']['mcq_answer'],'B')

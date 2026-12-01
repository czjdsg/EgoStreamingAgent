"""Standing tasks reply/use tools directly; no model-owned arming protocol."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.protocol_errors import REPAIR_INSTRUCTION
from streaming_agent.runtime import Session
from streaming_agent.task_contract import TASK_PROMPT, task_repair_state
from .fixtures_react import Model, Workers, add, call, frame, output, until


MODES = ['guidance', 'watch_once', 'watch_repeat', 'watch_until_cancel']


class DirectReplySchemaTests(unittest.TestCase):
    def test_normal_and_repair_contracts_have_no_arming_vocabulary(self):
        for enabled in [[], ['delegate'], ['memory_retrieve', 'image_crop', 'read_result']]:
            prompt, schema = model_contract({'features': {
                'visual_memory': True, 'profile_memory': False, 'asr': False,
                'hierarchical_memory': True, 'activity_memory': True, 'window_memory': True,
            }, 'enabled_tools': enabled})
            for word in ['armed', 'rearm', 'trigger']:
                self.assertNotIn(word, prompt)
                self.assertNotIn(word, json.dumps(schema))
                self.assertNotIn(word, REPAIR_INSTRUCTION)
        for line in TASK_PROMPT.splitlines():
            if line.startswith('{"speech"'):
                validate(json.loads(line))

    def test_removed_operations_are_not_silently_repaired_or_executed(self):
        for name in ['trigger', 'rearm']:
            with self.subTest(op=name), self.assertRaises(ContractError):
                validate({'tasks': [{'op': name, 'task_id': 'T1'}]})


class DirectReplyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        self.temp.cleanup()

    def make(self, callback, workers=None):
        ident = 'direct-' + str(len(self.sessions))
        model = Model(callback)
        session = Session(ident, model, workers or Workers(), Path(self.temp.name) / ident,
            AgentConfig(observation_interval=0, profile_memory_enabled=False, max_attempts=1))
        self.sessions.append(session)
        return session, model

    async def test_every_standing_mode_can_answer_at_registration(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                session, _ = self.make(lambda d, n: output(tasks=[add(mode=mode)], speech='Useful now', focus=['T1']))
                await session.submit(text='Help me', frame=frame(0))
                self.assertEqual(session.last_decision['status'], 'ok')
                self.assertEqual(session.jobs['reply_1']['result']['text'], 'Useful now')
                self.assertNotIn('armed', session.instructions['T1'])
                await session.acknowledge('reply_1')
                self.assertEqual(session.instructions['T1']['status'], 'active')
                self.assertIsNone(session.instructions['T1']['pending'])

    async def test_repeated_speech_needs_no_additional_operation_after_delivery(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                def respond(data, n):
                    return output(tasks=[add(mode=mode)] if n == 1 else [], speech=f'Observation {n}', focus=['T1'])
                session, model = self.make(respond)
                for t in range(3):
                    await session.submit(text='Help' if t == 0 else None, frame=frame(t))
                    reply = session.jobs[f'reply_{t+1}']
                    self.assertEqual(reply['video_time'], t)
                    await session.acknowledge(reply['id'])
                    self.assertEqual(session.instructions['T1']['status'], 'active')
                    self.assertIsNone(session.instructions['T1']['pending'])
                self.assertEqual(len(model.calls), 3)
                self.assertFalse(any(e['event']=='protocol_error' for e in session.trace.events))
                self.assertTrue(all('armed' not in json.dumps(m) for m in model.calls))

    async def test_silence_after_registration_then_later_direct_reply(self):
        def respond(data, n):
            if n == 1:
                return output(tasks=[add(mode='watch_repeat')])
            return output(speech='Now it happened', focus=['T1']) if n == 3 else output()
        session, model = self.make(respond)
        await session.submit(text='Watch', frame=frame(0))
        await session.submit(frame=frame(1))
        self.assertNotIn('reply_1', session.jobs)
        await session.submit(frame=frame(2))
        self.assertEqual(session.jobs['reply_1']['video_time'], 2)
        self.assertEqual(len(model.calls), 3)

    async def test_tool_only_work_automatically_gets_a_causal_branch(self):
        for kind in ['delegate', 'memory_retrieve']:
            with self.subTest(kind=kind):
                workers = Workers()
                gate = workers.gates[kind] = asyncio.Event()
                arguments = {'delegate': {'instruction': 'Check current evidence'},
                    'memory_retrieve': {'query': 'earlier cup'},
                    'image_crop': {'frame_id': 'f0', 'bbox_1000': [0, 0, 1000, 1000]}}[kind]
                def respond(data, n):
                    if n == 1:
                        return output(tasks=[add(mode='watch_repeat')], tools=[{'name': kind, 'arguments': arguments}])
                    return output(speech='Confirmed', focus=['T1'])
                session, _ = self.make(respond, workers)
                await session.submit(text='Watch', frame=frame(0))
                await until(lambda: session.jobs['tool_1']['status'] == 'running' or session.last_decision.get('status') != 'ok')
                self.assertEqual(session.jobs['tool_1']['task_id'], 'T1')
                pending = copy.deepcopy(session.instructions['T1']['pending'])
                self.assertEqual(pending['video_time'], 0)
                self.assertEqual(session.jobs['tool_1']['event_id'], pending['id'])
                gate.set()
                await session.wait_idle()
                self.assertNotIn('reply_1',session.jobs)
                await session.submit(frame=frame(1))
                self.assertNotEqual(session.jobs['reply_1']['event_ids']['T1'], pending['id'])
                self.assertEqual(session.jobs['reply_1']['video_time'],1)
                self.assertEqual(session.jobs['tool_1']['video_time'],0,'in-flight evidence keeps its original cutoff')
                await session.acknowledge('reply_1')
                self.assertIsNone(session.instructions['T1']['pending'])

    async def test_inspection_can_finish_silently_and_next_frame_can_speak(self):
        def respond(data, n):
            if n == 1:
                return output(tasks=[add(mode='watch_repeat')], tools=[call()])
            return output() if n == 2 else output(speech='Useful later', focus=['T1'])
        session, _ = self.make(respond)
        await session.submit(text='Watch', frame=frame(0))
        await session.wait_idle()
        await session.submit(frame=frame(1))
        self.assertIsNone(session.instructions['T1']['pending'])
        await session.submit(frame=frame(5))
        self.assertEqual(session.jobs['reply_1']['video_time'], 5)

    async def test_focus_selects_one_reply_while_other_task_runs_a_tool(self):
        workers = Workers(); gate = workers.gates['delegate'] = asyncio.Event()
        first = output(tasks=[add('T1', mode='watch_repeat'), add('T2', mode='guidance')],
            speech='T1 update', focus=['T1'],
            tools=[call(task='T2')])
        def respond(data, n):
            return copy.deepcopy(first) if n == 1 else output(speech='T2 evidence', focus=['T2'])
        session, _ = self.make(respond, workers)
        await session.submit(text='Watch both tasks', frame=frame(0))
        await until(lambda: session.jobs['tool_1']['status'] == 'running')
        self.assertEqual(session.jobs['reply_1']['task_revisions'], {'T1': 1})
        self.assertEqual(session.jobs['tool_1']['task_id'], 'T2')
        await session.acknowledge('reply_1')
        self.assertIsNone(session.instructions['T1']['pending'])
        self.assertIsNotNone(session.instructions['T2']['pending'])
        gate.set(); await until(lambda:session.jobs['tool_1']['status']=='completed')
        self.assertNotIn('reply_2',session.jobs)
        await session.submit(frame=frame(1))
        self.assertEqual(session.jobs['reply_2']['task_revisions'], {'T2': 1})

    async def test_reply_and_tool_for_same_task_retain_pending_until_tool_finishes(self):
        workers = Workers(); gate = workers.gates['delegate'] = asyncio.Event()
        def respond(data, n):
            if n == 1:
                return output(tasks=[add(mode='guidance')], speech='Initial update', focus=['T1'], tools=[call()])
            return output(speech='After evidence', focus=['T1'])
        session, _ = self.make(respond, workers)
        await session.submit(text='Help', frame=frame(0))
        await until(lambda: session.jobs['tool_1']['status'] == 'running')
        await session.acknowledge('reply_1')
        self.assertIsNotNone(session.instructions['T1']['pending'])
        gate.set(); await session.wait_idle()
        self.assertNotIn('reply_2',session.jobs)
        await session.submit(frame=frame(1))
        self.assertEqual(session.jobs['reply_2']['video_time'], 1)
        await session.acknowledge('reply_2')
        self.assertIsNone(session.instructions['T1']['pending'])

    async def test_one_shot_explicit_termination_still_waits_for_delivery(self):
        session, _ = self.make(lambda d, n: output(tasks=[add(mode='watch_once'),
            {'op': 'terminate', 'task_id': 'T1'}], speech='Done', focus=['T1']))
        await session.submit(text='Alert once', frame=frame(0))
        self.assertEqual(session.instructions['T1']['status'], 'active')
        await session.acknowledge('reply_1')
        self.assertEqual(session.instructions['T1']['status'], 'completed')

    async def test_wait_for_user_and_user_resume(self):
        def respond(data, n):
            if n == 1:
                return output(tasks=[add(mode='guidance'), {'op': 'wait_for_user', 'task_id': 'T1'}], speech='Which object?', focus=['T1'])
            if n == 2:
                return output()
            return output(tasks=[{'op': 'resume', 'task_id': 'T1'}], speech='Continuing with the red cup', focus=['T1'])
        session, _ = self.make(respond)
        await session.submit(text='Help', frame=frame(0)); await session.acknowledge('reply_1')
        self.assertEqual(session.instructions['T1']['status'], 'waiting_for_user')
        await session.submit(frame=frame(1))
        self.assertNotIn('reply_2', session.jobs)
        await session.submit(text='The red cup, please continue', frame=frame(2))
        self.assertEqual(session.instructions['T1']['status'], 'active')
        self.assertEqual(session.jobs['reply_2']['video_time'], 2)

    async def test_scene_can_create_an_autonomous_task_without_forging_user_input(self):
        session, _ = self.make(lambda d, n: output(tasks=[add(mode='guidance')], speech='Unrequested', focus=['T1']))
        await session.submit(frame=frame(0))
        self.assertEqual(session.last_decision['status'], 'ok')
        task = session.instructions['T1']
        self.assertEqual(task['origin'], 'assistant')
        self.assertIsNone(task['source_input_id'])
        self.assertEqual(task['source_input_ids'], [])
        self.assertEqual(session.jobs['reply_1']['source_input_ids'], [])
        self.assertFalse(session.inputs)

    async def test_repair_state_describes_direct_reply_without_permission_operations(self):
        session, _ = self.make(lambda d, n: output(tasks=[add(mode='watch_repeat')]))
        await session.submit(text='Watch', frame=frame(0))
        row = task_repair_state(list(session.instructions.values()), [], cutoff=0)['committed_tasks'][0]
        self.assertEqual(row['pending'], [])
        self.assertNotIn('armed', row)
        self.assertNotIn('trigger', row['available_ops'])
        self.assertNotIn('rearm', row['available_ops'])
        self.assertIn('directly', row['guidance'])

    async def test_direct_speech_needs_neither_a_task_nor_user_input(self):
        session, _ = self.make(lambda d, n: output(speech='Watch out for the open drawer.'))
        await session.submit(frame=frame(0))
        self.assertEqual(session.last_decision['status'], 'ok')
        self.assertFalse(session.instructions)
        self.assertEqual(session.jobs['reply_1']['task_revisions'], {})
        self.assertEqual(session.jobs['reply_1']['source_input_ids'], [])
        await session.acknowledge('reply_1')
        self.assertEqual(session.jobs['reply_1']['status'], 'delivered')

    async def test_unscoped_direct_speech_is_allowed_with_multiple_active_tasks(self):
        def respond(data, n):
            if n == 1:
                return output(tasks=[add('T1', mode='watch_repeat'), add('T2', mode='guidance')])
            return output(speech='A useful general observation')
        session, _ = self.make(respond)
        await session.submit(frame=frame(0))
        await session.submit(frame=frame(1))
        self.assertEqual(session.jobs['reply_1']['task_revisions'], {})
        self.assertEqual(session.last_decision['status'], 'ok')
        await session.acknowledge('reply_1')
        self.assertTrue(all(t['status']=='active' for t in session.instructions.values()))

    async def test_model_can_update_pause_resume_cancel_without_new_user_messages(self):
        ops = [add(mode='watch_repeat'),
            {'op':'update', 'task_id':'T1', 'text':'New observed subgoal', 'mode':'guidance'},
            {'op':'pause','task_id':'T1'}, {'op':'resume','task_id':'T1'}, {'op':'cancel','task_id':'T1'}]
        session, _ = self.make(lambda d, n: output(tasks=[ops[n-1]]))
        for t, expected in enumerate(['active','active','paused','active','cancelled']):
            await session.submit(frame=frame(t))
            self.assertEqual(session.instructions['T1']['status'], expected)
            self.assertEqual(session.last_decision['status'], 'ok')
        self.assertEqual(session.instructions['T1']['revision'], 5)
        self.assertEqual(session.instructions['T1']['source_input_ids'], [])
        self.assertFalse(session.inputs)

    async def test_autonomous_update_preserves_the_real_user_origin(self):
        def respond(data, n):
            if n == 1:
                return output(tasks=[add(text='Watch the cup', mode='watch_repeat')])
            return output(tasks=[{'op':'update','task_id':'T1','text':'The cup is lifted; track where it is set down','mode':'watch_repeat'}], speech='Tracking its new position', focus=['T1'])
        session, _ = self.make(respond)
        await session.submit(text='Watch the cup', frame=frame(0))
        await session.submit(frame=frame(1))
        task = session.instructions['T1']
        self.assertEqual(task['origin'], 'user_input')
        self.assertEqual(task['last_control_origin'], 'assistant')
        self.assertEqual(task['source_input_ids'], ['u1'])
        self.assertEqual(task['source_text'], 'Watch the cup')
        self.assertEqual(list(session.inputs), ['u1'])
        self.assertEqual(session.jobs['reply_1']['source_input_ids'], ['u1'])

    async def test_standalone_delegate_can_run_without_inventing_a_task(self):
        session, _ = self.make(lambda d, n: output(tools=[call()]) if n == 1 else output())
        await session.submit(frame=frame(0)); await session.wait_idle()
        self.assertEqual(session.jobs['tool_1']['status'], 'completed')
        self.assertIsNone(session.jobs['tool_1']['task_id'])
        self.assertFalse(session.instructions)

    async def test_multiple_control_operations_follow_array_order(self):
        def respond(data, n):
            if n == 1:return output(tasks=[add(mode='guidance')])
            return output(tasks=[{'op':'update','task_id':'T1','text':'Refined goal','mode':'guidance'},
                {'op':'pause','task_id':'T1'}, {'op':'resume','task_id':'T1'}],speech='Continuing the refined goal', focus=['T1'])
        session, _ = self.make(respond)
        await session.submit(frame=frame(0)); await session.submit(frame=frame(1))
        self.assertEqual(session.instructions['T1']['revision'],4)
        self.assertEqual(session.instructions['T1']['status'],'active')
        self.assertEqual(session.jobs['reply_1']['task_revisions'],{'T1':4})

    async def test_new_user_question_preserves_an_unrelated_queued_reply(self):
        def respond(data, n):
            tid='T'+str(n)
            return output(tasks=[add(tid, mode='question'), {'op':'terminate','task_id':tid}],speech='Answer '+str(n), focus=[tid])
        session, model = self.make(respond)
        await session.submit(text='First question',frame=frame(0))
        await session.submit(text='Second independent question',frame=frame(1))
        self.assertEqual(len(model.calls),2)
        self.assertEqual(session.jobs['reply_1']['status'],'ready')
        self.assertEqual(session.jobs['reply_2']['status'],'ready')
        await session.acknowledge('reply_1'); await session.acknowledge('reply_2')
        self.assertEqual([t['status'] for t in session.instructions.values()],['completed','completed'])

    async def test_standing_task_can_report_new_information_before_old_reply_is_delivered(self):
        session, model = self.make(lambda d,n: output(tasks=[add(mode='watch_repeat')] if n==1 else [],speech='Update '+str(n), focus=['T1']))
        await session.submit(frame=frame(0)); await session.submit(frame=frame(1))
        self.assertEqual(len(model.calls),2)
        self.assertEqual(session.jobs['reply_1']['video_time'],0)
        self.assertEqual(session.jobs['reply_2']['video_time'],1)
        self.assertNotEqual(session.jobs['reply_1']['event_ids'],session.jobs['reply_2']['event_ids'])
        await session.acknowledge('reply_1'); await session.acknowledge('reply_2')
        self.assertIsNone(session.instructions['T1']['pending'])

    async def test_partial_asr_does_not_forbid_direct_speech_or_task_completion(self):
        session, _ = self.make(lambda d,n: output())
        data,snapshot,_=session._build('frame',None)
        snapshot['audio_input']={'pending':[{'audio_id':'still-transcribing'}]}
        from streaming_agent.action_binding import bind_actions
        direct=bind_actions(session,output(speech='The stove is smoking'),data,snapshot)
        session._prepare(direct,snapshot,data)
        work=output(tasks=[add(mode='guidance'),{'op':'terminate','task_id':'T1'}],speech='The stove is off now', focus=['T1'])
        bound=bind_actions(session,work,data,snapshot)
        prepared=session._prepare(bound,snapshot,data)
        self.assertEqual(prepared[0]['T1']['status'],'active')

    def test_speech_has_no_hidden_character_cap(self):
        self.assertEqual(validate({'speech':{'text':'x'*7000,'focus':[]}})['speech']['text'],'x'*7000)
        self.assertEqual(validate({'tasks':[add(text='x'*9000,mode='guidance')]})['tasks'][0]['text'],'x'*9000)

    async def test_bad_tool_arguments_do_not_veto_speech_or_task_completion(self):
        first=output(tasks=[add(mode='question'), {'op':'terminate','task_id':'T1'}],
            speech='The cup is on the table', focus=['T1'],tools=[{'name':'image_crop','arguments':{'frame_id':'f0'}}])
        session, _ = self.make(lambda d,n:copy.deepcopy(first) if n==1 else output())
        await session.submit(frame=frame(0));await session.wait_idle()
        self.assertEqual(session.jobs['tool_1']['status'],'failed')
        self.assertFalse(session.jobs['tool_1']['error_details']['executed'])
        self.assertEqual(session.jobs['reply_1']['status'],'ready')
        self.assertEqual(session.jobs['reply_1']['result']['text'],'The cup is on the table')
        await session.acknowledge('reply_1')
        self.assertEqual(session.instructions['T1']['status'],'completed')

    async def test_speech_for_one_task_can_accompany_termination_of_another(self):
        first=output(tasks=[add('T1',mode='watch_repeat'),add('T2',mode='guidance'),
            {'op':'terminate','task_id':'T1'}],speech='Update for T2',focus=['T2'])
        session, _ = self.make(lambda d,n:copy.deepcopy(first) if n==1 else output())
        await session.submit(frame=frame(0))
        self.assertEqual(session.instructions['T1']['status'],'completed')
        self.assertEqual(session.instructions['T2']['status'],'active')
        self.assertEqual(session.jobs['reply_1']['task_revisions'],{'T2':1})
        self.assertEqual(session.jobs['reply_1']['termination_task_ids'],[])
        await session.acknowledge('reply_1')
        self.assertEqual(session.instructions['T2']['status'],'active')

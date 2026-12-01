"""Model-declared task IDs and explicit termination references; no endpoints."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.action_binding import bind_actions
from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError,model_contract,validate
from streaming_agent.runtime import Session
from .fixtures_react import Model,Workers,frame


def add(ident,text='Question',mode='question'):
    return {'op':'add','task_id':ident,'text':text,'mode':mode}


def finish(ident):return {'op':'terminate','task_id':ident}


class ExplicitIDContractTests(unittest.TestCase):
    def test_add_and_terminate_require_ids_even_if_the_target_would_be_unambiguous(self):
        for action in [{'op':'add','text':'Question','mode':'question'},{'op':'terminate'}]:
            with self.subTest(action=action),self.assertRaises(ContractError) as caught:
                validate({'tasks':[action]})
            self.assertTrue(any(i['path'].endswith('task_id') for i in caught.exception.issues))

    def test_ids_can_be_declared_and_referenced_in_the_same_output(self):
        value={'tasks':[add('question_cup'),finish('question_cup')],'speech':{'text':'A','focus':['question_cup']}}
        self.assertEqual(validate(value)['tasks'],value['tasks'])

    def test_ids_have_the_existing_identifier_structure(self):
        for ident in ['', '1bad','two words','x'*65]:
            with self.subTest(ident=ident),self.assertRaises(ContractError):
                validate({'tasks':[add(ident)]})

    def test_live_prompt_examples_all_follow_the_explicit_id_contract(self):
        for features in [{},{'hierarchical_memory':True,'activity_memory':True,'window_memory':True}]:
            prompt,_=model_contract({'features':features})
            examples=[json.loads(line) for line in prompt.splitlines() if line.startswith(('{"speech"','{"tasks"'))]
            self.assertTrue(examples)
            for example in examples:
                validate(example,activity_memory=bool(features),window_memory=bool(features))
                for op in example.get('tasks',[]):
                    if op['op'] in {'add','terminate'}:self.assertIn('task_id',op)

    def test_benchmark_prompts_do_not_teach_idless_add_or_termination(self):
        from streaming_agent.wearable import TASK_INSTRUCTIONS
        from streaming_agent.recording_eval import MCQ_INSTRUCTIONS
        from streaming_agent.ovobench import TASK_INSTRUCTIONS as OVO_INSTRUCTIONS
        for prompt in [*TASK_INSTRUCTIONS.values(),MCQ_INSTRUCTIONS,OVO_INSTRUCTIONS]:
            self.assertNotIn('without a task_id',prompt)
            self.assertNotIn('without task_id',prompt)


class ExplicitIDRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.sessions=[]

    async def asyncTearDown(self):
        for s in self.sessions:await s.close()
        self.temp.cleanup()

    def make(self,callback):
        s=Session('explicit',Model(callback),Workers(),Path(self.temp.name)/str(len(self.sessions)),
                  AgentConfig(observation_interval=0,max_attempts=1,profile_memory_enabled=False))
        self.sessions.append(s);return s

    async def test_custom_id_add_and_termination_use_one_call_and_finish_after_delivery(self):
        raw={'speech':{'text':'Answer','focus':['question_cup']},'tasks':[add('question_cup'),finish('question_cup')]}
        original=copy.deepcopy(raw)
        s=self.make(lambda d,n:raw if n==1 else {})
        await s.submit(text='Question',frame=frame(0))
        self.assertEqual(list(s.instructions),['question_cup'])
        self.assertEqual(len(s.foreground.calls),1)
        self.assertEqual(s.jobs['reply_1']['termination_task_ids'],['question_cup'])
        self.assertEqual(s.jobs['reply_1']['task_revisions'],{'question_cup':1})
        self.assertEqual(s.instructions['question_cup']['status'],'active')
        self.assertEqual(raw,original,'binding must not rewrite sampled intentions')
        await s.acknowledge('reply_1')
        self.assertEqual(s.instructions['question_cup']['status'],'completed')

    async def test_two_new_tasks_can_terminate_only_the_named_one_immediately(self):
        s=self.make(lambda d,n:{'tasks':[add('task_a','First'),add('task_b','Second'),finish('task_b')],
                               'speech':{'text':'Answer to second','focus':['task_b']}} if n==1 else {})
        await s.submit(text='First and second questions',frame=frame(0))
        self.assertEqual(s.last_decision['status'],'ok',s.last_decision)
        self.assertEqual(s.jobs['reply_1']['task_revisions'],{'task_b':1})
        # The other question can continue while this reply awaits delivery.
        self.assertGreaterEqual(len(s.foreground.calls),1)
        await s.acknowledge('reply_1')
        self.assertEqual(s.instructions['task_b']['status'],'completed')
        self.assertEqual(s.instructions['task_a']['status'],'active')

    async def test_missing_terminate_id_rejects_atomically_instead_of_guessing(self):
        s=self.make(lambda d,n:{'tasks':[add('task_a'),{'op':'terminate'}],
                               'speech':{'text':'Answer','focus':['task_a']}})
        await s.submit(text='Question',frame=frame(0));await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'skipped')
        self.assertEqual(s.instructions,{})
        self.assertFalse(any(j['kind']=='answer' for j in s.jobs.values()))

    async def test_duplicate_ids_in_one_response_are_rejected_without_any_task_commit(self):
        s=self.make(lambda d,n:{'tasks':[add('task_a'),add('task_a','Second')]})
        await s.submit(text='Two questions',frame=frame(0));await s.wait_idle()
        self.assertEqual(s.instructions,{})
        self.assertIn('already exists',s.last_decision['error'])

    async def test_unknown_termination_id_never_falls_back_to_the_new_task(self):
        s=self.make(lambda d,n:{'tasks':[add('task_a'),finish('task_b')],'speech':{'text':'Answer','focus':['task_a']}})
        await s.submit(text='Question',frame=frame(0));await s.wait_idle()
        self.assertEqual(s.instructions,{})
        self.assertIn('Unknown task task_b',s.last_decision['error'])

    async def test_ended_ids_cannot_be_reused_for_another_add(self):
        s=self.make(lambda d,n:{'tasks':[add('task_a'),finish('task_a')],
                               'speech':{'text':'Answer','focus':['task_a']}} if n==1 else {'tasks':[add('task_a','New question')]})
        await s.submit(text='Question',frame=frame(0));await s.acknowledge('reply_1');await s.wait_idle()
        await s.submit(text='New question',frame=frame(1));await s.wait_idle()
        self.assertEqual(s.instructions['task_a']['status'],'completed')
        self.assertIn('already exists',s.last_decision['error'])
        self.assertEqual(len(s.instructions),1)

    async def test_each_ordinary_observation_has_the_current_task_list_and_statuses(self):
        responses = {
            1: {'tasks': [add('watch_a', 'Watch the room', 'guidance'),
                          add('watch_b', 'Watch the door', 'guidance')]},
            3: {'tasks': [{'op': 'pause', 'task_id': 'watch_a'},
                          {'op': 'cancel', 'task_id': 'watch_b'}]},
        }
        session = self.make(lambda data, turn: responses.get(turn, {}))
        await session.submit(text='Watch the room and the door', frame=frame(0))
        for time in range(1, 4):
            await session.submit(frame=frame(time))
        snapshots = [json.loads(call[-1]['content'][0]['text'])['tasks']
                     for call in session.foreground.calls]
        active = [
            {'id': 'watch_a', 'text': 'Watch the room', 'mode': 'guidance', 'status': 'active', 'pending': []},
            {'id': 'watch_b', 'text': 'Watch the door', 'mode': 'guidance', 'status': 'active', 'pending': []},
        ]
        self.assertEqual(snapshots, [[], active, active, [
            {**active[0], 'status': 'paused'}, {'id': 'watch_b', 'status': 'cancelled'},
        ]])

    async def test_checkpoint_preserves_model_ids_and_they_remain_usable(self):
        s=self.make(lambda d,n:{'tasks':[add('question_cup'),{'op':'wait_for_user','task_id':'question_cup'}]} if n==1 else {})
        await s.submit(text='Question',frame=frame(0));await s.wait_idle()
        path=Path(self.temp.name)/'checkpoint/latest.json';await s.save_checkpoint(path)
        resumed=self.make(lambda d,n:{'tasks':[{'op':'resume','task_id':'question_cup'},finish('question_cup')],
                                     'speech':{'text':'Answer','focus':['question_cup']}} if n==1 else {})
        resumed.restore_checkpoint(path)
        self.assertEqual(list(resumed.instructions),['question_cup'])
        await resumed.submit(text='Continue',frame=frame(1));await resumed.wait_idle()
        await resumed.acknowledge('reply_1')
        self.assertEqual(resumed.instructions['question_cup']['status'],'completed')


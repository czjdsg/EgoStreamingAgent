"""Structurally valid model-authored choices survive task and context transitions."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.choice_tasks import validate_choice_registration
from streaming_agent.runtime import Session
from streaming_agent.task_contract import task_repair_state
from streaming_agent.workers import Workers
from .fixtures_react import Model, frame, output, say


STEM = 'Where did I put the purple package?'
OPTIONS = {'A': 'on the table', 'B': 'on the shelf', 'C': 'in the drawer', 'D': 'on the floor'}
REQUEST = STEM + '\n' + '\n'.join(f'{label}. {text}' for label, text in OPTIONS.items())


def choice(**changes):
    return {'op': 'add', 'task_id': 'T1', 'mode': 'choice', 'text': STEM, 'options': copy.deepcopy(OPTIONS), **changes}


def current_observation(messages):
    return json.loads(messages[-1]['content'][0]['text'])


class ChoiceSchemaTests(unittest.TestCase):
    def test_choice_requires_labeled_nonempty_options(self):
        valid = choice()
        self.assertEqual(validate({'tasks': [valid]})['tasks'][0], valid)
        for options in [None, {}, {'A': 'one'}, {'A': 'one', 'B': ''}, {'A': 'one', 'B': '   '}, ['one', 'two']]:
            with self.subTest(options=options), self.assertRaises(ContractError):
                item = choice(options=options)
                if options is None:
                    item.pop('options')
                validate({'tasks': [item]})

    def test_ordinary_question_cannot_carry_choice_options(self):
        with self.assertRaises(ContractError):
            validate({'tasks': [choice(mode='question')]})
        validate({'tasks': [{'op': 'add', 'task_id': 'T1', 'mode': 'question', 'text': 'What happened?'}]})

    def test_complete_choice_updates_are_required(self):
        item = choice(op='update', task_id='T1')
        validate({'tasks': [item]})
        item.pop('options')
        with self.assertRaises(ContractError):
            validate({'tasks': [item]})

    def test_choice_question_and_options_are_not_cut_to_a_short_label(self):
        validate({'tasks': [choice(text='Q' * 5000, options={'A': 'a' * 5000, 'B': 'b' * 5000})]})
        validate({'tasks': [{'op': 'add', 'task_id': 'T1', 'mode': 'question', 'text': 'Q' * 5000}]})

    def test_paraphrased_question_and_options_are_accepted_without_rewriting(self):
        item=choice(text='Where did the purple parcel go? Reply with its option label.',
            options={'A':'table','B':'shelf','C':'drawer','D':'floor'})
        original=copy.deepcopy(item)
        validate_choice_registration(item,REQUEST)
        self.assertEqual(item,original)
        validate_choice_registration(choice(text='Find the package location'),REQUEST)
        validate_choice_registration(choice(options={k:v+'.' for k,v in OPTIONS.items()}),REQUEST)

    def test_registration_checks_structure_instead_of_source_option_count_or_labels(self):
        for options in [
            {k:v for k,v in OPTIONS.items() if k!='D'},
            {**OPTIONS,'E':'another location'},
            {'X':'one location','Y':'another location'},
        ]:
            with self.subTest(options=options):
                item=choice(options=options);original=copy.deepcopy(item)
                validate_choice_registration(item,REQUEST)
                self.assertEqual(item,original)

    def test_compatibility_validator_still_enforces_the_public_structure(self):
        for item in [choice(text=' '),choice(options={'A':'one'}),
                     choice(options={'A':'one','B':''}),choice(options={'AA':'one','B':'two'})]:
            with self.subTest(item=item),self.assertRaises(ContractError):
                validate_choice_registration(item,REQUEST)

    def test_source_check_does_not_invent_visual_options(self):
        item = choice()
        before = copy.deepcopy(item)
        validate_choice_registration(item, 'Please answer the question shown in the video.')
        self.assertEqual(item, before)

    def test_live_prompt_examples_match_the_live_schema(self):
        prompt, schema = model_contract({'features': {'hierarchical_memory': True, 'activity_memory': True}})
        examples = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"speech"')]
        self.assertTrue(any(t.get('mode') == 'choice' for e in examples for t in e.get('tasks', [])))
        for example in examples:
            validate(example, require_memory=True, activity_memory=True)
        self.assertIn('self-contained', prompt)
        self.assertIn('options', schema['properties']['tasks']['items']['oneOf'][0]['properties'])


class ChoiceRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.resources = []

    async def asyncTearDown(self):
        for session, workers, model in self.resources:
            await session.close()
            await workers.close()
        self.temp.cleanup()

    def session(self, callback):
        cfg = AgentConfig(input_buffer_frames=1, context_frame_budget=2, profile_memory_enabled=False,
                          hierarchical_memory_enabled=True, structured_handoff_enabled=True,
                          observation_interval=0, max_attempts=2)
        directory = self.root / str(len(self.resources))
        workers = Workers({'runtime': vars(cfg), 'background': None}, directory / 'evidence')

        def respond(data, n):
            result = callback(data, n)
            if data.get('memory_update'):
                result['memory'] = [{'place': 'room', 'activity': 'I sort items'}] if not (data.get('memory_state') or {}).get('activity') else []
            return result

        model = Model(respond)
        session = Session('choice-test', model, workers, directory / 'trace', cfg)
        self.resources.append((session, workers, model))
        return session, workers, model

    async def test_two_rotations_restore_only_the_complete_choice_task(self):
        s, _, model = self.session(lambda d, n: output(tasks=[choice(), {'op': 'wait_for_user'}]) if n == 1 else output())
        for t in range(5):
            await s.submit(frame=frame(t), text=REQUEST if t == 0 else None)
            await s.wait_idle()
            self.assertEqual(s.last_decision['status'], 'ok', s.last_decision)
        handoffs = [current_observation(m) for m in model.calls if current_observation(m).get('resume')]
        self.assertEqual(len(handoffs), 2)
        for data in handoffs:
            task = data['tasks'][0]
            self.assertEqual(task['text'], STEM)
            self.assertEqual(task['options'], OPTIONS)
            self.assertEqual(task['mode'], 'choice')
            self.assertNotIn('source_text', task)
            self.assertNotIn('recent_dialogue', data)
            self.assertNotIn('user', data)
            self.assertNotIn('armed', task)
        self.assertEqual(s.state()['instructions'][0]['options'], OPTIONS)

    async def test_choice_state_survives_checkpoint_and_resume_without_supplements(self):
        s, _, _ = self.session(lambda d, n: output(tasks=[choice(), {'op': 'wait_for_user'}]) if n == 1 else output())
        await s.submit(frame=frame(0), text=REQUEST)
        await s.wait_idle()
        await s.save_checkpoint(self.root / 'checkpoint/latest.json')
        restored, _, model = self.session(lambda d, n: output(tasks=[{'op': 'resume'}, {'op': 'terminate', 'task_id': 'T1'}], speech=say('A',tids=['T1'])))
        restored.restore_checkpoint(self.root / 'checkpoint/latest.json')
        self.assertEqual(restored.instructions['T1']['options'], OPTIONS)
        await restored.submit(text='Continue.', frame=frame(1))
        await restored.wait_idle()
        self.assertEqual(restored.last_decision['status'], 'ok', restored.last_decision)
        self.assertEqual(restored.jobs['reply_1']['result']['text'], 'A')
        self.assertEqual(restored.instructions['T1']['status'], 'active')
        await restored.acknowledge('reply_1')
        self.assertEqual(restored.instructions['T1']['status'], 'completed')
        self.assertEqual(restored.instructions['T1']['options'], OPTIONS)

    async def test_structurally_invalid_registration_is_retried_without_partial_commit(self):
        def respond(data, n):
            item = choice()
            if n == 1:
                item['options']={'A':'on the table'}
            return output(tasks=[item, {'op': 'wait_for_user'}])
        s, workers, model = self.session(respond)
        await s.submit(frame=frame(0), text=REQUEST)
        await s.wait_idle()
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(list(s.instructions), ['T1'])
        self.assertEqual(s.instructions['T1']['options'], OPTIONS)
        self.assertEqual(workers.memory.db.execute('SELECT count(*) FROM am_activities').fetchone()[0], 0)
        self.assertEqual(len([e for e in s.trace.events if e['event']=='protocol_error']),1)

    async def test_paraphrased_choice_answers_in_one_call_without_source_comparison(self):
        item=choice(text='Locate the purple parcel; answer with a letter.',
            options={'A':'table','B':'shelf','C':'drawer','D':'floor'})
        s,_,model=self.session(lambda d,n:output(tasks=[copy.deepcopy(item),{'op':'terminate','task_id':'T1'}],speech=say('B',tids=['T1'])))
        await s.submit(frame=frame(0),text=REQUEST);await s.wait_idle()
        self.assertEqual(len(model.calls),1)
        self.assertEqual(s.last_decision['status'],'ok',s.last_decision)
        self.assertEqual(s.instructions['T1']['text'],item['text'])
        self.assertEqual(s.instructions['T1']['options'],item['options'])
        self.assertEqual(s.jobs['reply_1']['result']['text'],'B')
        await s.acknowledge('reply_1')
        self.assertEqual(s.instructions['T1']['status'],'completed')
        self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))

    async def test_shorter_option_list_is_kept_without_repair_or_source_fill(self):
        item=choice(text='Where is the purple parcel?',options={'A':'table','B':'shelf','C':'drawer'})
        s,_,model=self.session(lambda d,n:output(tasks=[copy.deepcopy(item),{'op':'wait_for_user'}]) if n==1 else output())
        await s.submit(frame=frame(0),text=REQUEST);await s.wait_idle()
        self.assertEqual(len(model.calls),1)
        self.assertEqual(s.instructions['T1']['options'],item['options'])
        self.assertNotIn('D',s.instructions['T1']['options'])
        self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))

    async def test_paraphrase_survives_rotation_and_checkpoint_resume(self):
        item=choice(text='Locate the purple parcel.',options={'A':'table','B':'shelf','C':'drawer','D':'floor'})
        s,_,model=self.session(lambda d,n:output(tasks=[copy.deepcopy(item),{'op':'wait_for_user'}]) if n==1 else output())
        for t in range(3):
            await s.submit(frame=frame(t),text=REQUEST if t==0 else None);await s.wait_idle()
        handoff=next(current_observation(m) for m in model.calls if current_observation(m).get('resume'))
        self.assertEqual(handoff['tasks'][0]['text'],item['text'])
        self.assertEqual(handoff['tasks'][0]['options'],item['options'])
        self.assertNotIn('source_text',handoff['tasks'][0])
        pointer=self.root/'paraphrased/latest.json';await s.save_checkpoint(pointer)
        resumed,_,_=self.session(lambda d,n:output())
        resumed.restore_checkpoint(pointer)
        self.assertEqual(resumed.instructions['T1']['text'],item['text'])
        self.assertEqual(resumed.instructions['T1']['options'],item['options'])

    async def test_choice_uses_question_event_and_needs_no_trigger(self):
        def respond(data, n):
            return output(tasks=[choice()]) if n == 1 else output(tasks=[{'op': 'terminate', 'task_id': 'T1'}], speech=say('B',tids=['T1']))
        s, _, model = self.session(respond)
        await s.submit(frame=frame(0), text=REQUEST)
        await s.wait_idle()
        self.assertEqual(s.instructions['T1']['kind'], 'question')
        self.assertEqual(len(model.calls), 1)
        await s.submit(frame=frame(1))
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(s.jobs['reply_1']['result']['text'], 'B')
        await s.acknowledge('reply_1')
        self.assertEqual(s.instructions['T1']['status'], 'completed')

    async def test_update_replaces_options_and_changing_type_removes_them(self):
        question = 'Which box did I move?'
        options = {'A': 'red box', 'B': 'blue box'}
        new_request = question + '\nA. red box\nB. blue box'
        def respond(data, n):
            if n == 1:
                return output(tasks=[choice(), {'op': 'wait_for_user'}])
            if n == 2:
                return output(tasks=[{'op': 'update', 'mode': 'choice', 'text': question, 'options': options}, {'op': 'wait_for_user'}])
            return output(tasks=[{'op': 'update', 'mode': 'question', 'text': 'Describe the scene.'}, {'op': 'wait_for_user'}])
        s, _, _ = self.session(respond)
        await s.submit(frame=frame(0), text=REQUEST)
        await s.submit(frame=frame(1), text=new_request)
        self.assertEqual(s.instructions['T1']['options'], options)
        await s.submit(frame=frame(2), text='Describe the scene.')
        self.assertEqual(s.instructions['T1']['mode'], 'question')
        self.assertNotIn('options', s.instructions['T1'])

    async def test_repair_state_keeps_choice_data_and_excludes_watch_operations(self):
        s, _, _ = self.session(lambda d, n: output(tasks=[choice(), {'op': 'wait_for_user'}]))
        await s.submit(frame=frame(0), text=REQUEST)
        state = task_repair_state(s.instructions.values(), [], cutoff=0)
        task = state['committed_tasks'][0]
        self.assertEqual(task['options'], OPTIONS)
        self.assertNotIn('armed', task)
        self.assertNotIn('trigger', task['available_ops'])
        self.assertNotIn('rearm', task['available_ops'])

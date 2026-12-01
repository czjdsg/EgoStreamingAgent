"""Reply scope is explicit model output; asynchronous turns expose one tool."""
import copy
from types import SimpleNamespace
import unittest

from streaming_agent.action_binding import bind_actions
from streaming_agent.agent_protocol import ContractError, PROTOCOL_VERSION, model_contract, validate
from .fixtures_react import output, say


def session(tasks=None):
    return SimpleNamespace(hierarchy=False, activity_memory=False, window_memory=False,
                           instructions=copy.deepcopy(tasks or {}))


def data(**changes):
    return {'user_inputs':[], **changes}


def task(ident, status='active'):
    return {'id':ident, 'revision':1, 'status':status}


class SpeechFocusContractTests(unittest.TestCase):
    def test_v31_defaults_to_structured_silence(self):
        self.assertEqual(PROTOCOL_VERSION, 31)
        self.assertEqual(validate({})['speech'], {'text':'', 'focus':[]})

    def test_explicit_single_and_multiple_scope(self):
        for focus in ([], ['T1'], ['T1','T2']):
            speech = {'text':'Answer', 'focus':focus}
            self.assertEqual(validate({'speech':speech})['speech'], speech)

    def test_old_string_and_missing_scope_are_rejected(self):
        for speech in ('', 'Answer', {'text':'Answer'}, {'text':'Answer','focus':'T1'},
                       {'text':'Answer','focus':['T1','T1']}, {'text':'Answer','focus':[],'tasks':[]}):
            with self.subTest(speech=speech), self.assertRaises(ContractError):
                validate({'speech':speech})

    def test_tasks_focus_is_removed_with_a_repair_hint(self):
        with self.assertRaises(ContractError) as caught:
            validate({'tasks':[{'op':'focus','task_id':'T1'}]})
        self.assertTrue(any('speech.focus' in issue.get('hint','') for issue in caught.exception.issues))

    def test_scope_is_not_inferred_from_task_or_input_context(self):
        known = session({'T1':task('T1')})
        result = bind_actions(known, output(speech='Independent'), data(focus_task_id='T1'))
        self.assertEqual(result['_speech_tasks'], [])
        result = bind_actions(session(), output(speech='Independent', tasks=[
            {'op':'add','task_id':'New1','text':'Question','mode':'question'},
            {'op':'terminate','task_id':'New1'}]), data())
        self.assertEqual(result['_speech_tasks'], [])

    def test_same_turn_task_can_be_explicitly_addressed_and_terminated(self):
        result = bind_actions(session(), output(speech='Answer', focus=['New1'], tasks=[
            {'op':'add','task_id':'New1','text':'Question','mode':'question'},
            {'op':'terminate','task_id':'New1'}]), data())
        self.assertEqual(result['_speech_tasks'], ['New1'])
        self.assertEqual(result['_terminate'], ['New1'])

    def test_invalid_focus_does_not_modify_committed_state(self):
        state = session({'T1':task('T1')})
        before = copy.deepcopy(state.instructions)
        for focus in (['Missing'], ['T1','Missing']):
            with self.subTest(focus=focus), self.assertRaises(ValueError):
                bind_actions(state, output(speech='Answer',focus=focus), data())
        self.assertEqual(state.instructions, before)

    def test_inactive_task_must_be_resumed_before_addressing_it(self):
        state = session({'T1':task('T1','paused')})
        with self.assertRaises(ValueError):
            bind_actions(state, output(speech='Answer',focus=['T1']), data())
        value = bind_actions(state, output(speech='Answer',focus=['T1'],tasks=[{'op':'resume','task_id':'T1'}]), data())
        self.assertEqual(value['_speech_tasks'], ['T1'])

    def test_declared_multi_task_scope_is_preserved(self):
        result = bind_actions(session({'T1':task('T1'),'T2':task('T2')}),
                              output(speech='Both',focus=['T2','T1']), data())
        self.assertEqual(result['_speech_tasks'], ['T2','T1'])

    def test_only_one_public_tool_call_per_turn(self):
        call = {'name':'delegate','arguments':{'instruction':'Check evidence'}}
        self.assertEqual(len(validate({'tools':[call]})['tools']), 1)
        with self.assertRaises(ContractError) as caught:
            validate({'tools':[call,call]})
        self.assertTrue(any('one tool' in issue.get('hint','') for issue in caught.exception.issues))

    def test_prompt_and_schema_describe_explicit_scope_and_async_tools(self):
        prompt, schema = model_contract({'features':{'visual_memory':False,'profile_memory':False,'asr':False},
                                         'enabled_tools':['delegate']})
        self.assertEqual(schema['properties']['speech']['type'], 'object')
        self.assertEqual(set(schema['properties']['speech']['required']), {'text','focus'})
        self.assertEqual(schema['properties']['tools']['maxItems'], 1)
        self.assertIn('Use focus:[]', prompt)
        self.assertIn('asynchronously', prompt)
        self.assertNotIn('up to 8 independent calls', prompt)
        self.assertNotIn('Tool rounds may continue at the SAME', prompt)
        self.assertNotIn('unambiguous task is inferred', prompt)

    def test_fixture_intents_also_use_explicit_scope(self):
        result = output(speech=say('Answer', tids=['T1'], complete=['T2']))
        self.assertEqual(result['speech'], {'text':'Answer','focus':['T1','T2']})
        self.assertEqual(result['tasks'], [{'op':'terminate','task_id':'T2'}])

"""Readable JSON guides preserve structural rules and strict native validation."""
import copy
import json
import unittest

import httpx
from jsonschema import Draft202012Validator

from streaming_agent.agent_protocol import ContractError, model_contract
from streaming_agent.foreground import ForegroundClient, observation_message
from streaming_agent.prompt_schema import display_schema, pretty_schema
from streaming_agent.window_memory import writer_contract, review_request


SETTINGS = {'features': {'hierarchical_memory': True, 'activity_memory': True,
    'window_memory': True, 'profile_memory': False}, 'enabled_tools': [
        'memory_retrieve', 'memory_browse', 'memory_inspect', 'memory_expand', 'image_crop', 'read_result']}


class PrettySchemaTests(unittest.TestCase):
    def test_schema_is_valid_json_with_two_space_indentation(self):
        for schema in [model_contract(SETTINGS)[1], writer_contract()[1]]:
            original = copy.deepcopy(schema)
            text = pretty_schema(schema)
            shown = json.loads(text)
            self.assertEqual(shown, display_schema(schema))
            self.assertEqual(text, json.dumps(shown, ensure_ascii=False, indent=2))
            self.assertIn('\n  "properties": {', text)
            self.assertEqual(schema, original)
            Draft202012Validator.check_schema(shown)

    def test_string_guards_are_internal_while_operational_limits_stay_visible(self):
        normal = model_contract(SETTINGS)[1]
        writer = writer_contract()[1]
        for schema in [normal, writer]:
            text = pretty_schema(schema)
            for keyword in ['minLength', 'maxLength', 'pattern']:
                self.assertNotIn('"' + keyword + '":', text)
        self.assertEqual(json.loads(pretty_schema(normal))['properties']['speech'], {'type': 'string'})
        self.assertNotIn('maxLength', normal['properties']['speech'])
        invalid_id = {'tasks': [{'op': 'terminate', 'task_id': 'not a valid id'}]}
        self.assertTrue(Draft202012Validator(display_schema(normal)).is_valid(invalid_id))
        self.assertFalse(Draft202012Validator(normal).is_valid(invalid_id))
        shown = display_schema(writer)
        representatives = shown['properties']['memory']['items']['properties']['interactions']['items']['properties']['representative_frame_ids']
        self.assertEqual(representatives['maxItems'], 3)

    def test_displayed_schema_accepts_and_rejects_the_same_task_and_tool_shapes(self):
        schema = model_contract(SETTINGS)[1]
        original, shown = [Draft202012Validator(s) for s in [schema, json.loads(pretty_schema(schema))]]
        cases = [({}, True), ({'tasks': [{'op': 'terminate'}]}, False),
            ({'tasks': [{'op': 'terminate', 'task_id': 'T1'}]}, True),
            ({'tasks': [{'op': 'add', 'task_id': 'T1', 'text': 'Question', 'mode': 'choice'}]}, False),
            ({'tools': [{'name': 'memory_retrieve', 'arguments': {'entity': 'cup'}}]}, True),
            ({'tools': [{'name': 'memory_retrieve', 'arguments': {'query': 'cup'}}]}, False),
            ({'tools': [{'name': 'memory_browse', 'arguments': {'node_id': 'activity_1', 'level': 'activity'}}]}, False)]
        for value, valid in cases:
            with self.subTest(value=value):
                self.assertEqual(original.is_valid(value), valid)
                self.assertEqual(shown.is_valid(value), valid)

    def test_disabled_tools_do_not_gain_parameter_shapes(self):
        settings = copy.deepcopy(SETTINGS)
        settings['enabled_tools'] = ['image_crop']
        shown = json.loads(pretty_schema(model_contract(settings)[1]))
        names = {s['properties']['name']['const'] for s in shown['properties']['tools']['items']['oneOf']}
        self.assertEqual(names, {'image_crop'})

    def test_writer_schema_is_separate_and_not_repeated_in_the_request(self):
        shown = json.loads(pretty_schema(writer_contract()[1]))
        self.assertEqual(set(shown['properties']), {'memory'})
        self.assertEqual(shown['required'], ['memory'])
        interaction = shown['properties']['memory']['items']['properties']['interactions']['items']
        self.assertEqual(interaction['properties']['representative_frame_ids']['maxItems'], 3)
        self.assertEqual(set(review_request()), {'instruction'})


class PrettyWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_schemas_unchanged_and_prompt_schemas_indented(self):
        calls = []

        def handle(request):
            body = json.loads(request.content)
            calls.append(body)
            writer = 'Memory output_schema:' in body['messages'][0]['content']
            return httpx.Response(200, json={'choices': [{'message': {
                'content': json.dumps({'memory': []} if writer else {})}, 'finish_reason': 'stop'}]})

        client = ForegroundClient({'model': 'test', 'base_url': 'http://model.invalid/v1',
                                   'output_format': 'json_schema'})
        await client.chat.http.client.aclose()
        client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        settings = {'role': 'system', 'content': 'Session settings: ' + json.dumps(SETTINGS)}
        try:
            await client.act([settings, observation_message({'time': 1})])
            await client.memorize([settings, observation_message({'time': 1,
                'memory_update': {'from_frame': 'f0', 'through_frame': 'f1'},
                'memory_request': review_request()})])
        finally:
            await client.close()
        expected = [model_contract(SETTINGS)[1], writer_contract()[1]]
        for body, schema in zip(calls, expected):
            self.assertEqual(body['response_format']['json_schema']['schema'], schema)
            system = body['messages'][0]['content']
            marker = 'Memory output_schema:' if 'Memory output_schema:' in system else 'Normal output_schema:'
            text = system.split(marker, 1)[1].split('\nSession settings: ', 1)[0].strip()
            self.assertEqual(json.loads(text), display_schema(schema))
            self.assertEqual(text, pretty_schema(schema))
            self.assertNotIn('Session settings:', system)

    async def test_pretty_schema_does_not_relax_output_validation(self):
        client = ForegroundClient({'model': 'test', 'base_url': 'http://model.invalid/v1'})
        await client.chat.http.client.aclose()
        client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={'choices': [{'message': {
                'content': '{"speech":123}'}, 'finish_reason': 'stop'}]})))
        try:
            with self.assertRaises(ContractError):
                await client.act([observation_message({'time': 1})])
        finally:
            await client.close()

"""JSON thinking is retained verbatim but never becomes a reply or action."""
import json
import unittest

import httpx

from streaming_agent.agent_protocol import ContractError
from streaming_agent.foreground import ForegroundClient, observation_message
from .fixtures_react import output


class JsonThinkingTests(unittest.IsolatedAsyncioTestCase):
    async def client(self, **settings):
        client = ForegroundClient({'model': 'test', 'base_url': 'https://model.invalid/v1', **settings})
        await client.chat.http.client.aclose()
        self.addAsyncCleanup(client.close)
        return client

    async def test_enabled_field_is_retained_but_only_formal_actions_are_returned(self):
        for fmt in ['json_object', 'json_schema']:
            with self.subTest(fmt=fmt):
                client = await self.client(thinking=True, output_format=fmt,
                                           enable_thinking=True, chat_template_kwargs={'enable_thinking': True})
                requests = []
                raw = json.dumps({'thinking': 'Maybe {"tools":[{"name":"delegate"}]} — only a hypothesis.',
                                  **output()}, ensure_ascii=False, indent=3) + '\n'
                def respond(request):
                    body = json.loads(request.content); requests.append(body)
                    return httpx.Response(200, json={'choices': [{'message': {'content': raw}, 'finish_reason': 'stop'}]})
                client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                value = await client.act([observation_message({'time': 1})])
                self.assertEqual(value, output())
                self.assertEqual(value.raw_text, raw)
                self.assertEqual(requests[0]['response_format']['type'], fmt)
                self.assertFalse(requests[0]['enable_thinking'])
                self.assertFalse(requests[0]['chat_template_kwargs']['enable_thinking'])
                system = requests[0]['messages'][0]['content']
                shown_schema = json.loads(system.split('\nNormal output_schema:', 1)[1])
                self.assertIn('thinking', shown_schema['properties'])
                self.assertNotIn('thinking', shown_schema['required'])
                self.assertNotIn('memory', shown_schema['properties'])
                if fmt == 'json_schema':
                    schema = requests[0]['response_format']['json_schema']['schema']
                    self.assertIn('thinking', schema['properties'])
                    self.assertNotIn('thinking', schema['required'])
                    self.assertNotIn('memory', schema['properties'])

    async def test_thinking_history_is_byte_identical_in_later_http_requests(self):
        client = await self.client(thinking=True)
        requests = []
        raw = '{\n   "thinking": "Check the earlier evidence — 暂时沉默。",\n   "tools": []\n}\n'
        def respond(request):
            body = json.loads(request.content)
            self.assertNotIn('enable_thinking', body)
            self.assertNotIn('chat_template_kwargs', body)
            requests.append(body)
            return httpx.Response(200, json={'choices': [{'message': {'content': raw}, 'finish_reason': 'stop'}]})
        client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        first = observation_message({'time': 1})
        value = await client.act([first])
        history = [first, {'role': 'assistant', 'content': value.raw_text}]
        await client.act([*history, observation_message({'time': 2})])
        await client.act([*history, observation_message({'time': 2}),
                          {'role': 'assistant', 'content': value.raw_text}, observation_message({'time': 3})])
        self.assertEqual(requests[1]['messages'], requests[2]['messages'][:len(requests[1]['messages'])])
        self.assertEqual(requests[1]['messages'][2]['content'], raw)
        self.assertEqual(requests[0]['messages'][0], requests[2]['messages'][0])

    async def test_invalid_thinking_or_action_contracts_are_not_repaired_or_executed(self):
        for enabled, raw in [(False, '{"thinking":"reason"}'),
                             (True, '[]'), (True, '"not an action object"'),
                             (True, '{"thinking":{}}'),
                             (True, '{"thinking":null}'),
                             (True, '{"thinking":"r","thinking":"again"}'),
                             (True, '<think>reason</think>{"thinking":"r"}'),
                             (True, '{"thinking":"r","unexpected":1}'),
                             (True, '{"thinking":"r"} trailing')]:
            with self.subTest(enabled=enabled, raw=raw):
                client = await self.client(thinking=enabled)
                client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json={'choices': [{'message': {'content': raw}, 'finish_reason': 'stop'}]})))
                with self.assertRaises(ContractError):
                    await client.act([observation_message({'time': 1})])

    async def test_empty_thinking_is_valid_and_truncation_still_rejects_actions(self):
        client = await self.client(thinking=True)
        for raw, reason in [('{"thinking":""}', 'stop'), ('{}', 'stop'), ('{"thinking":""}', 'length')]:
            client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={'choices': [{'message': {
                    'content': raw}, 'finish_reason': reason}]})))
            if reason == 'length':
                with self.assertRaisesRegex(ContractError, 'truncated'):
                    await client.act([observation_message({'time': 1})])
            else:
                self.assertEqual(await client.act([observation_message({'time': 1})]), output())


if __name__ == '__main__':
    unittest.main()

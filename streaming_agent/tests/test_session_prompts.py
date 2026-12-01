"""Session capabilities compile into the actual wire prompt, not a config dump."""
import copy
import json
import re
import unittest

import httpx
from jsonschema import Draft202012Validator

from streaming_agent.agent_protocol import model_contract
from streaming_agent.foreground import ForegroundClient, observation_message
from streaming_agent.real_time import epoch
from streaming_agent.window_memory import review_request, writer_contract
from .fixtures_react import frame


TOOLS = {'memory_retrieve', 'memory_browse', 'memory_inspect',
         'image_crop', 'read_result', 'delegate', 'profile_search', 'keyframe_write'}
FEATURES = {'visual_memory': True, 'hierarchical_memory': True,
            'activity_memory': True, 'window_memory': True,
            'profile_memory': False, 'asr': False, 'real_time_injection': False}


class SessionPromptTests(unittest.TestCase):
    def test_available_tools_match_instructions_and_schema_for_partial_capabilities(self):
        combinations = [[], ['image_crop'], ['memory_retrieve'], ['memory_browse'],
                        ['memory_inspect'], ['memory_inspect','image_crop'], ['read_result'], ['delegate'],
                        ['memory_retrieve', 'memory_inspect', 'image_crop', 'read_result']]
        for enabled in combinations:
            with self.subTest(enabled=enabled):
                settings = {'features': copy.deepcopy(FEATURES), 'enabled_tools': enabled}
                original = copy.deepcopy(settings)
                prompt, schema = model_contract(settings)
                Draft202012Validator.check_schema(schema)
                offered = {b['properties']['name']['const'] for b in schema['properties'].get(
                    'tools', {}).get('items', {}).get('oneOf', [])}
                self.assertEqual(offered, set(enabled))
                for name in TOOLS:
                    self.assertEqual(bool(re.search(r'\b' + name + r'\b', prompt)), name in offered, (name, prompt))
                for word in ['ASR', 'audio', 'profiles', 'preferences', 'Session settings:']:
                    self.assertNotIn(word, prompt)
                self.assertNotIn('preferences', schema['properties'])
                self.assertNotIn('memory', schema['properties'])
                self.assertEqual(settings, original)

    def test_feature_switches_control_profile_audio_and_capture_time_guidance(self):
        settings = {'features': copy.deepcopy(FEATURES), 'enabled_tools': ['profile_search', 'image_crop']}
        prompt, schema = model_contract(settings)
        self.assertNotIn('profile_search', prompt)
        self.assertNotIn('preferences', schema['properties'])
        self.assertIn('Infer dates/times from video clues only', prompt)
        settings['features'].update(profile_memory=True, asr=True, real_time_injection=True)
        prompt, schema = model_contract(settings)
        self.assertIn('profile_search:', prompt)
        self.assertIn('preferences', schema['properties'])
        self.assertIn('ASR', prompt)
        self.assertIn('audio segments by segment_id', prompt)
        self.assertIn('Use the ISO 8601 time on observations and frame labels', prompt)
        self.assertNotIn('Infer dates/times from video clues only', prompt)


class SessionPromptWireTests(unittest.IsolatedAsyncioTestCase):
    async def client(self, handler, **config):
        client = ForegroundClient({'base_url': 'http://model.invalid/v1', 'model': 'test', **config})
        await client.chat.http.client.aclose()
        client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.close)
        return client

    async def test_tool_image_uses_its_capture_time_with_the_same_wire_format(self):
        calls = []

        def handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]})

        client = await self.client(handler)
        settings = {'features': {**FEATURES, 'real_time_injection': True},
                    'enabled_tools': ['memory_inspect', 'image_crop']}
        source = {'role': 'system', 'content': 'Session settings: ' + json.dumps(settings)}
        earlier = '2026-01-01T08:00:01+08:00'
        latest = '2026-01-01T08:00:20+08:00'
        saved = {**frame(1).to_dict(), 'id': 'crop1', 'source_frame_id': 'f1'}
        original = observation_message({
            'time': 3, 'real_time': {'capture_time': latest, 'timezone': 'Asia/Shanghai', 'source': 'real'},
            'jobs': [{'id': 'tool_1', 'kind': 'image_crop', 'video_time': 3, 'status': 'completed',
                      'result': {'frames': [{'id': 'crop1', 'video_time': 1, 'source_frame_id': 'f1'}]}}],
        }, [saved], capture_times={'f1': epoch(earlier)})
        await client.act([source, original])
        content = calls[0]['messages'][-1]['content']
        value = json.loads(content[0]['text'])
        self.assertEqual(value['time'], latest)
        self.assertNotIn('real_time', value)
        self.assertEqual(value['jobs'][0]['time'], latest)
        self.assertEqual(value['jobs'][0]['result']['frames'],
                         [{'id': 'crop1', 'source_frame_id': 'f1', 'time': earlier}])
        self.assertEqual(content[1]['text'], f'Frame crop1, time {earlier}')
        self.assertEqual(set(content[2]), {'type', 'image_url'})
        self.assertEqual(json.loads(original['content'][0]['text'])['time'], 3)

    async def test_internal_settings_never_reach_normal_or_writer_and_prefix_remains_stable(self):
        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append(body)
            writer = 'review_range' in json.loads(body['messages'][-1]['content'][0]['text'])
            return httpx.Response(200, json={'choices': [{'message': {
                'content': json.dumps({'records': []} if writer else {})}, 'finish_reason': 'stop'}]})

        client = await self.client(handler, output_format='json_schema')
        settings = {'features': copy.deepcopy(FEATURES), 'enabled_tools': ['image_crop'],
                    'limits': {'active_tasks': 8, 'tools': 32, 'autonomous_turns': 16},
                    'harness_only_sentinel': 'do-not-send-this-config'}
        carrier = lambda: {'role': 'system', 'content': 'Session settings: ' + json.dumps(settings)}
        first = observation_message({'time': 1})
        result = await client.act([carrier(), first])
        history = [first, {'role': 'assistant', 'content': result.raw_text}]
        settings['limits']['tools'] = 99
        await client.act([carrier(), *history, observation_message({'time': 2})])
        await client.memorize([carrier(), *history, observation_message({'time': 2,
            'review_range': {'from_frame': 'f0', 'through_frame': 'f1'}, **review_request()})])
        for call in calls:
            wire = json.dumps(call)
            for text in ['Session settings:', 'enabled_tools', 'active_tasks', 'autonomous_turns',
                         'harness_only_sentinel', 'do-not-send-this-config']:
                self.assertNotIn(text, wire)
        self.assertEqual(calls[0]['messages'][0], calls[1]['messages'][0])
        self.assertEqual(calls[0]['messages'], calls[1]['messages'][:len(calls[0]['messages'])])
        self.assertEqual(calls[0]['response_format']['json_schema']['schema'], model_contract(settings)[1])
        writer = calls[2]
        self.assertEqual(writer['response_format']['json_schema']['schema'], writer_contract()[1])
        self.assertEqual(writer['messages'][0], calls[0]['messages'][0])
        self.assertNotIn('Do not inventory', writer['messages'][0]['content'])
        self.assertIn('Do not inventory', json.loads(writer['messages'][-1]['content'][0]['text'])['instruction'])

    async def test_custom_system_instructions_are_preserved(self):
        calls = []

        def handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]})

        client = await self.client(handler)
        await client.act([{'role': 'system', 'content': 'Always respond in Chinese.'}, observation_message({'time': 1})])
        self.assertIn('Always respond in Chinese.', calls[0]['messages'][0]['content'])

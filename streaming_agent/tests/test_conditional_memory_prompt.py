"""Actual wire contracts and same-turn identity, with no model/service calls."""
import copy
import json
import re
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.action_binding import bind_actions
from streaming_agent.agent_protocol import model_contract, validate
from streaming_agent.foreground import ForegroundClient, observation_message
from streaming_agent.protocol_errors import repair_feedback
from streaming_agent.runtime import Session
from streaming_agent.window_memory import RETIRED_FIELDS, review_request
from streaming_agent.workers import Workers
from .fixtures_react import Model, frame
from .test_window_memory import observation


FEATURES={'hierarchical_memory':True,'activity_memory':True,'window_memory':True}
CHOICE={'op':'add','task_id':'T2','mode':'choice','text':'Where is the cup?',
        'options':{'A':'on the table','B':'on the shelf'}}
QUESTION='Where is the cup?\nA. on the table\nB. on the shelf'


class ConditionalContractTests(unittest.TestCase):
    def test_normal_contract_has_no_writing_shape_or_instructions(self):
        prompt,schema=model_contract({'features':FEATURES})
        self.assertNotIn('memory',schema['properties'])
        self.assertNotIn('memory',schema['required'])
        self.assertNotIn('Do not inventory',prompt)
        self.assertNotIn('Every non-final patch',prompt)
        names={v['properties']['name']['const'] for v in schema['properties']['tools']['items']['oneOf']}
        self.assertTrue({'memory_retrieve','memory_inspect'}<=names)
        self.assertNotIn('memory_expand',names)
        requested=review_request()
        self.assertIn('Do not inventory',requested['instruction'])
        self.assertEqual(requested['output_schema']['required'],['records'])
        self.assertNotIn('memory',schema['properties'],'review schema must not mutate the system contract')

    def test_current_task_policy_and_all_examples_use_the_live_contract(self):
        prompt,schema=model_contract({'features':FEATURES})
        self.assertIn('current tasks',prompt)
        self.assertIn('only a recent portion of the video',prompt)
        self.assertIn('insufficient to solve it',prompt)
        self.assertNotIn('memory_state',prompt)
        self.assertNotIn('memory_update',prompt)
        self.assertIn('activities gives a brief chronological overview',prompt)
        self.assertNotRegex(prompt,r'(?i)\b(?:restore\w*|recover\w*|handoff|compaction|checkpoint|journal|memories)\b')
        self.assertNotRegex(prompt,r'\bmemory\b','technical identifiers remain, but prose uses current state and records')
        examples=[json.loads(line) for line in prompt.splitlines() if line.startswith('{')]
        for example in examples:validate(example,activity_memory=True,window_memory=True)
        self.assertTrue(any(any(op.get('mode')=='choice' for op in e.get('tasks',[])) and e.get('tools') and not e.get('speech') for e in examples),
                        'choice-with-retrieval is demonstrated without an interim answer')
        from streaming_agent.wearable import TASK_INSTRUCTIONS
        from streaming_agent.recording_eval import MCQ_INSTRUCTIONS
        from streaming_agent.ovobench import TASK_INSTRUCTIONS as OVO_INSTRUCTIONS
        for instructions in [*TASK_INSTRUCTIONS.values(),MCQ_INSTRUCTIONS,OVO_INSTRUCTIONS]:
            self.assertNotRegex(instructions,r'(?i)\b(?:restore\w*|recover\w*|handoff|compaction|checkpoint|memories|memory)\b')

    def test_ordinary_repair_never_teaches_the_writing_schema(self):
        ordinary=repair_feedback(ValueError('bad task'),{},window_memory=True,memory_requested=False)
        self.assertNotIn('memory',ordinary['instruction'])
        self.assertNotIn('Every item requires id',ordinary['instruction'])
        review=repair_feedback(ValueError('bad segment'),{},window_memory=True,memory_requested=True)
        self.assertIn('Every item requires id',review['instruction'])

    def test_multiple_new_tasks_cannot_silently_fall_back_to_an_old_input_focus(self):
        session=SimpleNamespace(instructions={'T1':{'id':'T1','status':'active','revision':1}},
            hierarchy=False,activity_memory=False,window_memory=False)
        data={'focus_task_id':'T1','user_inputs':[{'id':'u2','processed':False,'text':'Two new questions','video_time':1}]}
        result={'tasks':[{'op':'add','task_id':'T2','mode':'question','text':'First question'},
            {'op':'add','task_id':'T3','mode':'question','text':'Second question'},{'op':'terminate'}]}
        with self.assertRaisesRegex(ValueError,'task_id'):
            bind_actions(session,result,data)
        self.assertEqual(list(session.instructions),['T1'])


class ConditionalRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.resources=[]

    async def asyncTearDown(self):
        for s,w,m in self.resources:
            await s.close();await w.close()
            if isinstance(m,ForegroundClient):await m.close()
        self.temp.cleanup()

    def make(self,model,*,budget=3,**runtime):
        cfg=AgentConfig(input_buffer_frames=1,context_frame_budget=budget,observation_interval=0,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True,
            profile_memory_enabled=False,max_attempts=2,**runtime)
        path=self.root/str(len(self.resources));w=Workers({'runtime':vars(cfg)},path/'evidence')
        s=Session('conditional',model,w,path/'trace',cfg);self.resources.append((s,w,model));return s

    async def test_independent_memory_schema_leaves_normal_system_and_prefix_stable(self):
        for output_format in ('json_object','json_schema'):
            calls=[]
            def handler(request):
                body=json.loads(request.content);calls.append(body)
                d=observation(body['messages'])
                value={'records':[{'id':'activity_1','place':'room','activity':'I read a book'}]} if 'review_range' in d else {}
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
            client=ForegroundClient({'base_url':'http://model.test/v1','model':'test','image_transport':'base64','output_format':output_format})
            await client.chat.http.client.aclose()
            client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
            s=self.make(client, real_time_enabled=True, real_time_injection=True,
                        real_time_source='simulated')
            for t in range(4):
                await s.submit(frame=frame(t));await s.wait_idle()
                self.assertEqual(s.last_decision['status'],'ok',s.last_decision)
            normal=[c for c in calls if 'review_range' not in observation(c['messages'])]
            writers=[c for c in calls if 'review_range' in observation(c['messages'])]
            self.assertEqual(len(normal),4);self.assertEqual(len(writers),1)
            system=normal[0]['messages'][0]
            self.assertTrue(all(c['messages'][0]==system for c in normal))
            self.assertEqual(writers[0]['messages'][0],system)
            self.assertNotIn('Do not inventory',system['content'])
            schema_text=system['content'].split('Normal output_schema:',1)[1].split('\nSession settings: ',1)[0]
            shown_schema=json.loads(schema_text)
            self.assertIn('speech',shown_schema['properties'])
            self.assertNotIn('memory',shown_schema['properties'])
            self.assertIn('\n  "properties": {',schema_text)
            for a,b in zip(normal[:2],normal[1:3]):
                self.assertEqual(b['messages'][:len(a['messages'])],a['messages'])
            for i,c in enumerate(normal):
                d=json.loads(next(m for m in reversed(c['messages']) if m['role']=='user')['content'][0]['text'])
                self.assertFalse(RETIRED_FIELDS & d.keys())
                self.assertNotIn('real_time', d)
                self.assertEqual(d['time'], f'2026-01-01T08:00:0{i}+08:00')
                self.assertEqual(c['messages'][-1]['content'][1]['text'], f"Frame f{i}, time {d['time']}")
                self.assertEqual('activities' in d,i==3)
                if i==3:
                    self.assertEqual(d['activities'], [{
                        'id': 'activity_1', 'activity': 'I read a book',
                        'time': {'start': '2026-01-01T08:00:00+08:00',
                                 'end': '2026-01-01T08:00:02+08:00'},
                    }])
                if output_format=='json_schema':
                    schema=c['response_format']['json_schema']['schema']
                    self.assertNotIn('memory',schema['properties'])
                    self.assertNotIn('memory',schema['required'])
            review=writers[0]
            d=observation(review['messages'])
            self.assertEqual(d['time'], '2026-01-01T08:00:02+08:00')
            self.assertNotIn('real_time', d)
            self.assertEqual(review['messages'][-1]['content'][1]['text'],
                             'Frame f2, time 2026-01-01T08:00:02+08:00')
            self.assertIn('Do not inventory',d['instruction'])
            self.assertEqual(set(d['output_schema']['properties']),{'records'})
            self.assertFalse(RETIRED_FIELDS & d.keys())
            if output_format=='json_schema':
                schema=review['response_format']['json_schema']['schema']
                self.assertEqual(set(schema['properties']),{'records'})
                self.assertEqual(schema['required'],['records'])
            self.assertEqual(len(normal[-1]['messages']),2,'new window starts from a fresh ordinary observation')
            self.assertEqual(s.model_calls,{'foreground':4,'compaction':0,'memory':1})

    async def test_memory_review_repair_keeps_original_request_and_required_schema(self):
        calls=[]
        def handler(request):
            body=json.loads(request.content);calls.append(body)
            data = observation(body['messages'])
            value = {'records':[{'id':'activity_1','place':'room','activity':'I read'}]} if 'repair' in data else {}
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
        client=ForegroundClient({'base_url':'http://model.test/v1','model':'test','image_transport':'base64','output_format':'json_schema'})
        await client.chat.http.client.aclose();client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        s=self.make(client,budget=2)
        for t in range(2):await s.submit(frame=frame(t));await s.wait_idle()
        self.assertEqual(len(calls),4)
        self.assertEqual(s.last_decision['status'],'ok')
        first, retry = [c for c in calls if 'review_range' in observation(c['messages'])]
        self.assertTrue(all(c['response_format']['json_schema']['schema']['required'] == ['records'] for c in (first, retry)))
        self.assertEqual(first['messages'][:-1], retry['messages'][:-1])
        self.assertEqual(first['messages'][-1]['content'][1:], retry['messages'][-1]['content'][1:])
        update = observation(retry['messages'])
        self.assertIn('repair', update)
        self.assertEqual(update['review_range'], observation(first['messages'])['review_range'])

    async def test_new_choice_terminates_itself_even_with_an_older_active_task(self):
        def respond(d,n):
            if n==1:return {'tasks':[{'op':'add','task_id':'T1','text':'Keep observing the room','mode':'guidance'}]}
            if n==2:return {'tasks':[copy.deepcopy(CHOICE),{'op':'terminate','task_id':'T2'}],'speech':{'text':'B','focus':['T2']}}
            return {}
        model=Model(respond);s=self.make(model,budget=128)
        await s.submit(frame=frame(0),text='Keep observing the room');await s.wait_idle()
        self.assertEqual(s.instructions['T1']['status'],'active')
        await s.submit(frame=frame(1),text=QUESTION);await s.wait_idle()
        self.assertEqual(len(model.calls),2,'no schema repair or extra question turn')
        self.assertEqual(s.last_decision['status'],'ok')
        self.assertEqual(list(s.instructions),['T1','T2'])
        reply=s.jobs['reply_1']
        self.assertEqual(reply['task_id'],'T2')
        self.assertEqual(reply['termination_task_ids'],['T2'])
        self.assertEqual(s.instructions['T2']['status'],'active','completion waits for delivery')
        await s.acknowledge('reply_1')
        self.assertEqual(s.instructions['T2']['status'],'completed')
        self.assertEqual(s.instructions['T1']['status'],'active')
        self.assertEqual(s.instructions['T2']['options'],CHOICE['options'])

    async def test_speech_focus_repair_uses_the_same_object_format(self):
        scenarios = [('T1', False), ('T1', True), ('Guide1', False)]
        for task_id, final in scenarios:
            with self.subTest(task_id=task_id, end_of_stream=final):
                repairs = []

                def handler(request):
                    body = json.loads(request.content)
                    data = observation(body['messages'])
                    if 'protocol_error' in data:
                        repairs.append(data)
                        value = {'speech': {'text': '', 'focus': []}}
                    elif task_id == 'T1' and data['time'] == 0:
                        value = {'speech': {'text': 'Done', 'focus': ['T1']}, 'tasks': [
                            {'op': 'add', 'task_id': 'T1', 'mode': 'question', 'text': 'What is here?'},
                            {'op': 'terminate', 'task_id': 'T1'},
                        ]}
                    else:
                        value = {'speech': {'text': 'Rejected reply', 'focus': [task_id]}}
                    return httpx.Response(200, json={'choices': [
                        {'message': {'content': json.dumps(value)}, 'finish_reason': 'stop'},
                    ]})

                client = ForegroundClient({'base_url': 'http://model.test/v1', 'model': 'test'})
                await client.chat.http.client.aclose()
                client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                session = self.make(client, budget=128)
                if task_id == 'T1':
                    await session.submit(frame=frame(0), text='What is here?')
                    await session.acknowledge('reply_1')
                    self.assertEqual(session.instructions['T1']['status'], 'completed')
                await session.submit(frame=frame(1), end_of_stream=final)
                await session.wait_idle()
                self.assertEqual(session.last_decision['status'], 'ok', session.last_decision)
                self.assertEqual(len(repairs), 1)
                repair = repairs[0]
                self.assertIn('not active' if task_id == 'T1' else 'unknown task', repair['protocol_error'])
                text = repair['instruction']
                examples = [json.loads(line) for line in text.splitlines() if line.startswith('{"speech"')]
                self.assertEqual([e['speech']['focus'] for e in examples], [['T1'], []])
                for example in examples:
                    validate(example, activity_memory=True, window_memory=True, end_of_stream=final)
                self.assertIn('active task IDs from repair_state.committed_tasks', text)
                self.assertNotIn('optional JSON string', text)
                self.assertNotIn('Do not use a nested object', text)
                self.assertEqual(session.answer_count, 1 if task_id == 'T1' else 0)

    async def test_two_new_tasks_with_bare_terminate_fail_without_allocating_identity(self):
        model=Model(lambda d,n:{'tasks':[{'op':'add','task_id':'T1','mode':'question','text':'First question'},
            {'op':'add','task_id':'T2','mode':'question','text':'Second question'},{'op':'terminate'}],'speech':{'text':'Answer','focus':[]}})
        s=self.make(model,budget=128)
        await s.submit(frame=frame(0),text='First question. Second question.');await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'skipped')
        self.assertEqual(s.instructions,{})
        self.assertFalse(any(j['kind']=='answer' for j in s.jobs.values()))
        self.assertIn('task_id',s.last_decision['error'])

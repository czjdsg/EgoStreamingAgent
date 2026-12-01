"""Structured speech keeps exact text and explicit task ownership through delivery."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError,model_contract,validate
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from .fixtures_react import Model,Workers,frame


class SpeechStringContractTests(unittest.TestCase):
    def test_schema_object_and_optional_silence(self):
        _,schema=model_contract()
        speech=schema['properties']['speech']
        self.assertEqual(speech['type'],'object')
        self.assertEqual(speech['default'],{'text':'','focus':[]})
        self.assertEqual(set(speech['properties']),{'text','focus'})
        self.assertEqual(validate({})['speech'],{'text':'','focus':[]})
        self.assertEqual(validate({'speech':{'text':'','focus':[]}})['speech'],{'text':'','focus':[]})
        text='  你好\n回答 A。  '
        self.assertEqual(validate({'speech':{'text':text,'focus':['q1']}})['speech'],{'text':text,'focus':['q1']})

    def test_complete_speech_object_preserves_text_without_mutation(self):
        raw={'speech':{'text':'A','focus':['q1']}};before=copy.deepcopy(raw)
        self.assertEqual(validate(raw)['speech'],raw['speech'])
        self.assertEqual(raw,before)
        for value in [None,False,3,[],{},'A',{'text':'A'}, {'text':3,'focus':[]},
                      {'text':'A','focus':[],'kind':'final'},
                      {'text':'A','focus':['q1','q1']}]:
            with self.subTest(value=value),self.assertRaises(ContractError):
                validate({'speech':value})

    def test_all_prompt_examples_advertise_structured_speech(self):
        prompt,_=model_contract({'features':{'hierarchical_memory':True,'activity_memory':True,'window_memory':True}})
        for line in prompt.splitlines():
            if line.startswith(('{"speech"','{"tasks"')):
                example=json.loads(line)
                if 'speech' in example:
                    self.assertEqual(set(example['speech']),{'text','focus'})
                    validate(example)


class SpeechStringRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_string_reply_and_explicit_termination_deliver_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            text='第一行\n第二行'
            model=Model(lambda d,n:{'speech':{'text':text,'focus':['q1']},'tasks':[
                {'op':'add','task_id':'q1','mode':'question','text':'Question'},
                {'op':'terminate','task_id':'q1'}]} if n==1 else {})
            session=Session('string',model,Workers(),Path(tmp),AgentConfig(observation_interval=0,profile_memory_enabled=False))
            try:
                await session.submit(text='Question',frame=frame(0));await session.wait_idle()
                self.assertEqual(session.last_decision['status'],'ok',session.last_decision)
                self.assertEqual(session.jobs['reply_1']['result']['text'],text)
                self.assertEqual(session.last_decision['output']['speech'],{'text':text,'focus':['q1']})
                self.assertEqual(session.instructions['q1']['status'],'active')
                await session.acknowledge('reply_1')
                self.assertEqual(session.instructions['q1']['status'],'completed')
                delivered=next(e for e in session.trace.events if e['event']=='answer_ready')
                self.assertEqual(delivered['text'],text)
            finally:await session.close()

    async def test_whitespace_string_is_silence_without_reply_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            session=Session('silent',Model(lambda d,n:{'speech':{'text':'  \n ','focus':[]}}),Workers(),Path(tmp),
                            AgentConfig(observation_interval=0,profile_memory_enabled=False))
            try:
                await session.submit(frame=frame(0));await session.wait_idle()
                self.assertFalse(any(j['kind']=='answer' for j in session.jobs.values()))
                self.assertEqual(session.last_decision['status'],'ok')
            finally:await session.close()

    async def test_wire_schema_and_assistant_prefix_are_not_rewritten(self):
        requests=[]
        raw='{\n  "speech": {"text": "好的，继续观察。", "focus": []}\n}\n'
        def handler(request):
            body=json.loads(request.content);requests.append(body)
            content=raw if len(requests)==1 else '{}'
            return httpx.Response(200,json={'choices':[{'message':{'content':content},'finish_reason':'stop'}]})
        client=ForegroundClient({'base_url':'http://model.test/v1','model':'test','image_transport':'base64','output_format':'json_schema'})
        await client.chat.http.client.aclose();client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with tempfile.TemporaryDirectory() as tmp:
            session=Session('wire',client,Workers(),Path(tmp),AgentConfig(observation_interval=0,profile_memory_enabled=False))
            try:
                await session.submit(text='Observe the room',frame=frame(0))
                await session.acknowledge('reply_1')
                await session.submit(frame=frame(1));await session.wait_idle()
                self.assertEqual(requests[0]['response_format']['json_schema']['schema']['properties']['speech']['type'],'object')
                self.assertEqual(requests[1]['messages'][len(requests[0]['messages'])]['content'],raw)
                self.assertEqual(requests[1]['messages'][:len(requests[0]['messages'])],requests[0]['messages'])
            finally:await session.close();await client.close()

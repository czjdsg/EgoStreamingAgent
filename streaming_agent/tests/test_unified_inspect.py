"""One public inspection tool for representatives, local context and activity frames."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, model_contract, validate, tool_argument_issues
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import frame


FEATURES={'visual_memory':True,'hierarchical_memory':True,'activity_memory':True,
          'window_memory':True,'asr':False,'profile_memory':False}


class UnifiedInspectContractTests(unittest.TestCase):
    def test_removed_name_is_not_offered_or_accepted(self):
        for enabled in [None,['memory_retrieve','memory_inspect','memory_expand'],['memory_expand']]:
            settings={'features':FEATURES}
            if enabled is not None:settings['enabled_tools']=enabled
            prompt,schema=model_contract(settings)
            self.assertNotIn('memory_expand',prompt)
            self.assertNotIn('memory_expand',json.dumps(schema))
        with self.assertRaises(ContractError):
            validate({'tools':[{'name':'memory_expand','arguments':{'interaction_id':'interaction_1'}}]},
                activity_memory=True,window_memory=True)
        self.assertTrue(tool_argument_issues({'name':'memory_expand','arguments':{'interaction_id':'interaction_1'}},0,activity_memory=True))


class UnifiedInspectStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=ActivityMemory(Path(self.temp.name)/'memory')

    async def asyncTearDown(self):
        await self.store.close();self.temp.cleanup()

    def populate(self,reps=('f0','f60','f119')):
        fs=[scene(i) for i in range(120)]
        self.store.commit_activity_patches('s',[{'id':'a1','activity':'I prepare tea',
            'interactions':[{'text':'I fill a cup','representative_frame_ids':list(reps)}],
            'entities':[{'name':'cup','frame_id':'f1'}]}],fs,fs,119,'first')

    async def test_default_interaction_read_keeps_representatives_only(self):
        self.populate()
        result=await self.store.inspect('s',{'interaction_id':'interaction_1'},119)
        self.assertEqual(result['returned_frame_ids'],['f0','f60','f119'])
        self.assertEqual(result['remaining_frame_count'],117)
        self.assertNotIn('memory_expand',json.dumps(result))

    async def test_explicit_limit_gets_unseen_nearby_context_without_mutating_arguments(self):
        self.populate();args={'interaction_id':'interaction_1','limit':8};saved=copy.deepcopy(args)
        result=await self.store.inspect('s',args,119,exclude_frame_ids=['f0','f60','f119'])
        self.assertEqual(args,saved)
        self.assertEqual(result['returned_frame_ids'],['f1','f2','f58','f59','f61','f62','f117','f118'])
        self.assertEqual(result['selection'],'near_representatives')

    async def test_time_without_limit_gets_eight_context_frames(self):
        self.populate()
        args={'interaction_id':'interaction_1','time':{'relative':{'start_ago':'PT100S','end_ago':'PT90S'}}}
        result=await self.store.inspect('s',args,119)
        self.assertEqual(result['returned_frame_ids'],[f'f{i}' for i in range(19,27)])
        self.assertNotIn('limit',args)

    async def test_empty_representatives_stay_empty_but_context_can_be_read(self):
        self.populate(())
        first=await self.store.inspect('s',{'interaction_id':'interaction_1'},119)
        self.assertEqual(first['frames'],[])
        self.assertEqual(first['remaining_frame_count'],120)
        context=await self.store.inspect('s',{'interaction_id':'interaction_1','limit':8},119)
        self.assertEqual(len(context['frames']),8)
        self.assertEqual(context['returned_frame_ids'][0],'f0')
        self.assertEqual(context['returned_frame_ids'][-1],'f119')
        self.assertEqual(context['selection'],'uniform_activity_context')
        self.assertEqual(self.store._representatives('s','interaction_1',119),[])

    async def test_entity_original_and_cited_view_are_unchanged(self):
        self.populate()
        fs=[scene(i) for i in range(120,124)]
        self.store.commit_activity_patches('s',[{'id':'a1','entities':[{'name':'cup','frame_id':'f122'}]}],fs,fs,123,'later')
        latest=await self.store.inspect('s',{'entity_id':'entity_1'},123)
        old=await self.store.inspect('s',{'entity_id':'entity_1','frame_id':'f1'},123)
        self.assertEqual(latest['returned_frame_ids'],['f122'])
        self.assertEqual(old['returned_frame_ids'],['f1'])
        self.assertTrue(latest['frames'][0]['image'].startswith('data:image/'))


class UnifiedInspectRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_tool_arguments_reach_the_model_and_context_images_are_delivered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=AgentConfig(context_frame_budget=4,input_buffer_frames=1,
                observation_interval=0,hierarchical_memory_enabled=True,structured_handoff_enabled=True,profile_memory_enabled=False)
            workers=Workers({'runtime':vars(cfg)},root/'memory');fs=[scene(i) for i in range(120)]
            workers.memory.commit_activity_patches('s',[{'id':'a1','activity':'I prepare tea','interactions':[
                {'text':'I fill a cup','representative_frame_ids':['f0','f60','f119']}]}],fs,fs,119,'old')
            calls=[]
            def reply(request):
                body=json.loads(request.content);calls.append(body)
                data=json.loads(next(m for m in reversed(body['messages']) if m['role']=='user')['content'][0]['text'])
                if data.get('user'):
                    value={'tasks':[{'op':'add','task_id':'T1','text':'Inspect the earlier interaction','mode':'question'}],
                           'tools':[{'name':'memory_retrieve','arguments':{'interaction':'fill a cup'}}]}
                else:
                    completed = {j.get('kind'): j['result'] for j in data.get('jobs', [])
                                 if j.get('status') == 'completed' and 'result' in j}
                    if 'memory_inspect' in completed:
                        value={'speech':{'text':'Done','focus':['T1']},'tasks':[{'op':'terminate','task_id':'T1'}]}
                    elif 'memory_retrieve' in completed:
                        fact = completed['memory_retrieve']['entries'][0]['interactions'][0]
                        value = {'tools': [{'name': 'memory_inspect', 'arguments': {
                            'interaction_id': fact['id'], 'limit': 16}}]}
                    else:
                        value = {}
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
            client=ForegroundClient({'base_url':'http://model.invalid/v1','model':'test','output_format':'json_schema'})
            await client.chat.http.client.aclose();client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(reply))
            session=Session('s',client,workers,root/'trace',cfg)
            try:
                self.assertNotIn('memory_expand',workers.available_tools)
                self.assertNotIn('memory_expand',session.model_settings['enabled_tools'])
                await session.submit(frame=frame(130),text='Inspect the earlier interaction')
                self.assertTrue(await session.wait_idle(5))
                self.assertEqual(len(calls),1)
                self.assertEqual(session.prompt.frame_ids(),{'f130'})
                await session.submit(frame=frame(131))
                self.assertTrue(await session.wait_idle(5))
                self.assertEqual(len(calls),2)
                read=next(j for j in session.jobs.values() if j['kind']=='memory_inspect')
                self.assertEqual(read['status'],'completed')
                self.assertEqual(len(read['result']['frames']),16)
                await session.submit(frame=frame(132))
                self.assertTrue(await session.wait_idle(5))
                self.assertEqual(len(calls),3)
                self.assertEqual(len(session.prompt.frame_ids()),19)
                self.assertFalse(any(e['event']=='protocol_error' for e in session.trace.events))
                for body in calls:
                    self.assertNotIn('memory_expand',body['messages'][0]['content'])
                    self.assertNotIn('memory_expand',json.dumps(body['response_format']))
                self.assertEqual(calls[0]['messages'][0],calls[-1]['messages'][0])
                await session.acknowledge('reply_1')
                self.assertEqual(session.instructions['T1']['status'],'completed')
            finally:
                await session.close();await workers.close();await client.close()

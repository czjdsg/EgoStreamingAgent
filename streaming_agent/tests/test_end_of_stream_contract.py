"""End-of-video contracts keep read tools and forbid memory maintenance."""
import copy
import json
from types import SimpleNamespace
import unittest

import httpx

from streaming_agent.action_binding import bind_actions
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.foreground import ForegroundClient, observation_message


def settings(**features):
    return {'end_of_stream':True, 'enabled_tools':['memory_retrieve','memory_inspect','image_crop'],
            'features':{'visual_memory':True,'hierarchical_memory':True,
                        'activity_memory':True,'window_memory':True,'profile_memory':False, **features}}


class EndOfStreamContractTests(unittest.TestCase):
    def test_memory_is_optional_then_forbidden_in_all_eof_modes(self):
        for window in (False,True):
            for activity in (False,True):
                with self.subTest(window=window,activity=activity):
                    parsed=validate({},end_of_stream=True,require_memory=True,
                                    window_memory=window,activity_memory=activity)
                    self.assertNotIn('memory',parsed)
                    for memory in ([],[{'activity':'Invented'}]):
                        with self.assertRaises(ContractError):
                            validate({'memory':memory},end_of_stream=True,require_memory=True,
                                     window_memory=window,activity_memory=activity)

    def test_memory_and_profile_writes_cannot_be_bound(self):
        state=SimpleNamespace(hierarchy=True,activity_memory=True,window_memory=True,
                              end_of_stream=True,instructions={})
        for output in ({'memory':[]}, {'preferences':[{'op':'forget','key':'example'}]},
                       {'tools':[{'name':'keyframe_write','arguments':{'frame_id':'f0'}}]}):
            with self.subTest(output=output),self.assertRaises(ContractError):
                bind_actions(state,output,{'user_inputs':[]})

    def test_read_argument_shapes_survive_without_changing_normal_contract(self):
        for window,activity in ((False,False),(False,True),(True,True)):
            value=settings(window_memory=window,activity_memory=activity)
            normal=copy.deepcopy(value);normal.pop('end_of_stream')
            before=model_contract(normal)
            prompt,schema=model_contract(value)
            self.assertNotIn('memory',schema['properties'])
            self.assertNotIn('memory',schema.get('required',[]))
            tools=lambda s:{b['properties']['name']['const']:b['properties']['arguments']
                for b in s['properties']['tools']['items']['oneOf']}
            self.assertEqual(tools(before[1]),tools(schema))
            self.assertIn('until you return no tools',prompt)
            self.assertNotIn('Every foreground output MUST contain memory',prompt)
            self.assertEqual(model_contract(normal),before)


class EndOfStreamWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_native_schema_and_validator_both_disable_writing(self):
        requests=[]
        reply={'speech':{'text':'Done','focus':[]}}
        def respond(request):
            body=json.loads(request.content);requests.append(body)
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(reply)},
                                                      'finish_reason':'stop'}]})
        client=ForegroundClient({'base_url':'http://model.test/v1','model':'fixture',
                                 'output_format':'json_schema'})
        await client.chat.http.client.aclose()
        client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            carrier={'role':'system','content':'Session settings: '+json.dumps(settings(window_memory=False))}
            ordinary={'role':'system','content':'Session settings: '+json.dumps(
                {**settings(window_memory=False), 'end_of_stream': False})}
            reply={'memory': []}
            previous=observation_message({'time':4,'tasks':[]})
            sampled=await client.act([ordinary, previous])
            reply={'speech':{'text':'Done','focus':[]}}
            messages=[carrier,previous,{'role':'assistant','content':sampled.raw_text},
                      observation_message({'time':5,'end_of_stream':True,'tasks':[]})]
            result=await client.act(messages)
            self.assertEqual(result['speech'],reply['speech'])
            self.assertEqual(requests[1]['messages'][:len(requests[0]['messages'])], requests[0]['messages'])
            schema=requests[1]['response_format']['json_schema']['schema']
            self.assertNotIn('memory',schema['properties'])
            self.assertNotIn('memory',schema.get('required',[]))
            reply={'memory':[]}
            with self.assertRaises(ContractError):await client.act(messages)
        finally:
            await client.close()

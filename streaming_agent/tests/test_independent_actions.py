"""Rejected activity updates must not swallow independently valid user work."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model,Workers as FakeWorkers,frame,output,call,say,until
from .fixtures_activity_overview import ObservationModel,observation

QUESTION='Where is the cup?\nA. on the table\nB. on the shelf'
CHOICE={'op':'add','task_id':'T1','mode':'choice','text':'Where is the cup?',
        'options':{'A':'on the table','B':'on the shelf'}}


class IndependentActionsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.resources=[]

    async def asyncTearDown(self):
        for s,w,m in self.resources:
            await s.close();await w.close()
            if isinstance(m,ForegroundClient):await m.close()
        self.temp.cleanup()

    def make(self,model):
        cfg=AgentConfig(input_buffer_frames=1,context_frame_budget=2,observation_interval=0,
            max_attempts=2,hierarchical_memory_enabled=True,structured_handoff_enabled=True,
            profile_memory_enabled=False)
        folder=self.root/str(len(self.resources));w=Workers({'runtime':vars(cfg)},folder/'evidence')
        s=Session('partial',model,w,folder/'trace',cfg);self.resources.append((s,w,model));return s,w

    @unittest.skip('Retired combined foreground/memory transaction or user-only task authorization; v30 uses an independent writer and autonomous tasks.')
    async def test_complete_wire_response_preserves_reply_when_record_schema_keeps_failing(self):
        bodies=[]
        def handler(request):
            body=json.loads(request.content);bodies.append(body)
            user=json.loads(next(m for m in reversed(body['messages']) if m['role']=='user')['content'][0]['text'])
            if len(bodies) in [2,3]:
                value={'memory':[{'place':'room','activity':'I inspect a shelf','from_frame':'f0'}],
                    'speech':'B','tasks':[copy.deepcopy(CHOICE),{'op':'terminate','task_id':'T1'}]}
            else:value={}
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
        m=ForegroundClient({'base_url':'http://model.test/v1','model':'test','image_transport':'base64'})
        await m.chat.http.client.aclose();m.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        s,w=self.make(m)
        await s.submit(frame=frame(0));await s.wait_idle()
        await s.submit(frame=frame(1),text=QUESTION);await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'partial')
        self.assertEqual(len(bodies),3,'existing bounded attempts, no extra model call')
        self.assertEqual(s.jobs['reply_1']['result']['text'],'B')
        self.assertEqual(s.instructions['T1']['status'],'active')
        self.assertEqual(s.skipped_turns,[],'the entire user turn was not discarded')
        self.assertEqual(w.activity_overview('partial',1),[],'no rejected record was stored')
        self.assertEqual(s.memory_schedule.skipped_frame_ids,{'f0','f1'})
        self.assertEqual(s.memory_schedule.pending,{})
        self.assertEqual(len([e for e in s.trace.events if e['event']=='protocol_error']),2)
        await s.acknowledge('reply_1');self.assertEqual(s.instructions['T1']['status'],'completed')
        await s.submit(frame=frame(2));await s.wait_idle()
        current=json.loads(bodies[-1]['messages'][-1]['content'][0]['text'])
        self.assertEqual(current['activities'],[])
        self.assertEqual(len([e for e in s.trace.events if e['event']=='answer_ready']),1)

    @unittest.skip('Retired combined foreground/memory transaction or user-only task authorization; v30 uses an independent writer and autonomous tasks.')
    async def test_semantic_record_failure_preserves_answer_but_not_bad_entity(self):
        def respond(d,n):
            if not d.get('memory_update'):return {}
            return {'memory':[{'place':'room','activity':'I inspect a shelf',
                'entities':[{'name':'imagined cup','frame_id':'not_observed'}]}],
                'speech':{'text':'B'},'tasks':[copy.deepcopy(CHOICE),{'op':'terminate','task_id':'T1'}]}
        s,w=self.make(ObservationModel(respond))
        await s.submit(frame=frame(0));await s.wait_idle()
        await s.submit(frame=frame(1),text=QUESTION);await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'partial')
        self.assertEqual(s.jobs['reply_1']['result']['text'],'B')
        self.assertEqual(w.activity_overview('partial',1),[])
        self.assertEqual(list(s.instructions),['T1'],'retries allocate no duplicate IDs')

    @unittest.skip('Retired combined foreground/memory transaction or user-only task authorization; v30 uses an independent writer and autonomous tasks.')
    async def test_valid_read_request_survives_bad_record_and_result_can_finish_task(self):
        def respond(d,n):
            if d.get('memory_update') and d['time']==1:
                return {'memory':[{'place':'desk','activity':'I read a book'}]}
            if d.get('memory_update') and d['time']==3:
                return {'memory':[{'place':'desk','activity':'I invent a change',
                    'entities':[{'name':'bad object','frame_id':'invented'}]}],
                    'tasks':[{'op':'add','task_id':'T1','mode':'question','text':'What did I do earlier?'}],
                    'tools':[{'name':'memory_browse','arguments':{'node_id':'activity_1'}}]}
            if d.get('jobs') and any(j.get('status')=='completed' and j.get('kind')=='memory_browse' for j in d['jobs']):
                return {'speech':{'text':'I read a book.'},'tasks':[{'op':'terminate','task_id':'T1'}]}
            return {}
        m=ObservationModel(respond);s,w=self.make(m)
        for t in range(4):
            await s.submit(frame=frame(t),text='What did I do earlier?' if t==3 else None);await s.wait_idle()
        tools=[j for j in s.jobs.values() if j['kind']=='memory_browse']
        self.assertEqual(len(tools),1)
        self.assertEqual(tools[0]['status'],'completed')
        self.assertEqual(s.jobs['reply_1']['result']['text'],'I read a book.')
        self.assertEqual(list(s.instructions),['T1'])
        self.assertEqual([a['activity'] for a in w.activity_overview('partial',3)],['I read a book'])
        self.assertEqual(len([e for e in s.trace.events if e['event']=='foreground_partial_commit']),1)

    @unittest.skip('Retired combined foreground/memory transaction or user-only task authorization; v30 uses an independent writer and autonomous tasks.')
    async def test_invalid_task_still_rejects_every_action(self):
        m=ObservationModel(lambda d,n:{'memory':[{'activity':'I do something','from_frame':'f0'}],
            'tasks':[{'op':'add','task_id':'T1','mode':'choice','text':'Where is the cup?'}],
            'speech':{'text':'B'}} if d.get('memory_update') else {})
        s,w=self.make(m)
        await s.submit(frame=frame(0));await s.wait_idle()
        await s.submit(frame=frame(1),text=QUESTION);await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'skipped')
        self.assertEqual(s.instructions,{})
        self.assertFalse(any(j['kind']=='answer' for j in s.jobs.values()))

    @unittest.skip('Retired combined foreground/memory transaction or user-only task authorization; v30 uses an independent writer and autonomous tasks.')
    async def test_task_authorization_still_checked_after_record_is_isolated(self):
        m=ObservationModel(lambda d,n:{'memory':[{'place':'room','activity':'I inspect a shelf',
            'entities':[{'name':'bad','frame_id':'invented'}]}],
            'tasks':[{'op':'add','task_id':'T1','mode':'question','text':'Unrequested work'}]} if d.get('memory_update') else {})
        s,w=self.make(m)
        for t in range(2):await s.submit(frame=frame(t));await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'skipped')
        self.assertEqual(s.instructions,{})

    async def test_truncated_json_is_never_treated_as_a_valid_independent_answer(self):
        calls=[]
        def handler(request):
            calls.append(request)
            text='{}' if len(calls)==1 else '{"speech":{"text":"B"},"memory":['
            return httpx.Response(200,json={'choices':[{'message':{'content':text},
                'finish_reason':'stop' if len(calls)==1 else 'length'}]})
        m=ForegroundClient({'base_url':'http://model.test/v1','model':'test','image_transport':'base64'})
        await m.chat.http.client.aclose();m.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        s,w=self.make(m)
        await s.submit(frame=frame(0));await s.wait_idle()
        await s.submit(frame=frame(1),text=QUESTION);await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'skipped')
        self.assertEqual(s.instructions,{})
        self.assertFalse(any(j['kind']=='answer' for j in s.jobs.values()))

    @unittest.skip('Retired combined foreground/memory transaction or user-only task authorization; v30 uses an independent writer and autonomous tasks.')
    async def test_partial_actions_checkpoint_does_not_repeat_reply_after_continuation(self):
        def respond(d,n):
            if not d.get('memory_update'):return {}
            return {'memory':[{'place':'room','activity':'I inspect a shelf',
                'entities':[{'name':'bad','frame_id':'invented'}]}],
                'speech':{'text':'B'},'tasks':[copy.deepcopy(CHOICE),{'op':'terminate','task_id':'T1'}]}
        s,w=self.make(ObservationModel(respond))
        await s.submit(frame=frame(0));await s.wait_idle()
        await s.submit(frame=frame(1),text=QUESTION);await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'partial')
        pointer=self.root/'partial-checkpoint/latest.json';await s.save_checkpoint(pointer)
        model=ObservationModel(lambda d,n:{})
        continued,store=self.make(model);continued.restore_checkpoint(pointer)
        self.assertEqual(continued.jobs['reply_1']['result']['text'],'B')
        self.assertEqual(continued.jobs['reply_1']['status'],'ready')
        await continued.acknowledge('reply_1')
        self.assertEqual(continued.instructions['T1']['status'],'completed')
        await continued.submit(frame=frame(2));await continued.wait_idle()
        self.assertEqual(len(model.calls),1)
        self.assertEqual([j['id'] for j in continued.jobs.values() if j['kind']=='answer'],['reply_1'])
        self.assertEqual(store.activity_overview('partial',2),[])


class ReceivedToolResultTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skip('Retired exact foreground scheduling assertion; v30 treats result paging and task completion independently and may process new results before delivery.')
    async def test_result_paging_can_accompany_termination_and_returns_after_delivery(self):
        def respond(d,n):
            if n==1:return output(tasks=[{'op':'add','task_id':'T1','mode':'question','text':'Question'}],tools=[call()])
            if n==2:
                page=call('read_result',args={'job_id':'tool_1','offset':0,'limit':6000})
                return output(tools=[page],speech=say('B'),tasks=[{'op':'terminate','task_id':'T1'}])
            return output()
        model=Model(respond);workers=FakeWorkers()
        with tempfile.TemporaryDirectory() as tmp:
            s=Session('page',model,workers,Path(tmp),AgentConfig(observation_interval=0,max_attempts=2,profile_memory_enabled=False))
            try:
                await s.submit(text='Question',frame=frame(0));await s.wait_idle()
                self.assertEqual(s.last_decision['status'],'ok',s.last_decision)
                self.assertEqual(len(model.calls),2)
                page=next(j for j in s.jobs.values() if j['kind']=='read_result')
                self.assertEqual(page['task_id'],'T1')
                await until(lambda:page['status']=='completed')
                self.assertEqual(page['status'],'completed')
                self.assertEqual(len([e for e in s.trace.events if e['event']=='answer_ready']),1)
                self.assertEqual(s.jobs['reply_1']['result']['text'],'B')
                await s.acknowledge('reply_1');await s.wait_idle()
                self.assertEqual(s.instructions['T1']['status'],'completed')
                self.assertTrue(any(j['id']==page['id'] and j.get('status')=='completed' for messages in model.calls[2:] for j in observation(messages).get('jobs',[])))
                self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))
            finally:await s.close()

    @unittest.skip('Retired exact foreground scheduling assertion; v30 treats result paging and task completion independently and may process new results before delivery.')
    async def test_unreceived_backend_completion_does_not_block_termination(self):
        class RacingWorkers(FakeWorkers):
            def __init__(self):super().__init__();self.release=asyncio.Event()
            async def run(self,kind,payload):
                self.calls.append((kind,copy.deepcopy(payload)))
                if payload['arguments']['instruction']=='slow':await self.release.wait()
                return {'text':payload['arguments']['instruction']+' result'}
        workers=RacingWorkers();holder={}
        async def respond(d,n):
            if n==1:
                return output(tasks=[copy.deepcopy(CHOICE)],tools=[
                    call(args={'instruction':'fast'}),call(args={'instruction':'slow'})])
            if n==2:
                workers.release.set()
                await until(lambda:holder['session'].jobs['tool_2']['status']=='completed')
                return output(speech=say('B'),tasks=[{'op':'terminate','task_id':'T1'}])
            return output()
        model=Model(respond)
        with tempfile.TemporaryDirectory() as tmp:
            s=Session('race',model,workers,Path(tmp),AgentConfig(observation_interval=0,max_attempts=2,profile_memory_enabled=False));holder['session']=s
            try:
                await s.submit(text=QUESTION,frame=frame(0));await s.wait_idle()
                self.assertEqual(s.last_decision['status'],'ok',s.last_decision)
                self.assertEqual(len(model.calls),2)
                original=observation(model.calls[1]);self.assertFalse(any(j['id']=='tool_2' and j.get('status')=='completed' for j in original.get('jobs',[])))
                answers=[e for e in s.trace.events if e['event']=='answer_ready']
                self.assertEqual(len(answers),1)
                self.assertEqual(answers[0]['turn_id'],'r2')
                await s.acknowledge('reply_1');self.assertEqual(s.instructions['T1']['status'],'completed')
                await s.wait_idle()
                self.assertTrue(any(j['id']=='tool_2' and j.get('status')=='completed' for messages in model.calls[2:] for j in observation(messages).get('jobs',[])))
                self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))
            finally:await s.close()

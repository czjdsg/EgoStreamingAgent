"""Speech and valid tool calls can coexist without extra routing fields."""
import asyncio
import copy
from pathlib import Path
import tempfile
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError,validate
from streaming_agent.runtime import Session
from .test_independent_actions import CHOICE,QUESTION
from .fixtures_activity_overview import observation
from .fixtures_react import Model,Workers,call,frame,output,say,until


class SpeechToolSchemaTests(unittest.TestCase):
    def test_regular_focus_and_speech_tools_need_no_new_fields(self):
        value={'speech':{'text':'A','focus':['T1']},
               'tools':[{'name':'memory_retrieve','arguments':{'query':'cup'}}]}
        validate(value)
        with self.assertRaises(ContractError):
            validate({'tasks':[{'op':'focus','task_id':'T1','scope':'speech'}]})


class SpeechToolExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.sessions=[]

    async def asyncTearDown(self):
        for s in self.sessions:await s.close()
        self.temp.cleanup()

    def session(self,model,workers):
        s=Session('coexist',model,workers,Path(self.temp.name),
            AgentConfig(observation_interval=0,max_attempts=1,profile_memory_enabled=False))
        self.sessions.append(s);return s

    async def test_choice_answer_and_new_tool_are_both_committed(self):
        workers=Workers();gate=workers.gates['delegate']=asyncio.Event()
        model=Model(lambda d,n:output(tasks=[copy.deepcopy(CHOICE)],
            speech=say('B',tids=['T1']),tools=[call()]) if n==1 else output())
        s=self.session(model,workers)
        await s.submit(text=QUESTION,frame=frame(0))
        await until(lambda:'reply_1' in s.jobs or bool(s.skipped_turns))
        self.assertIn('reply_1',s.jobs,s.last_decision)
        self.assertIn('tool_1',s.jobs)
        self.assertEqual(s.jobs['reply_1']['result']['text'],'B')
        self.assertIn(s.jobs['tool_1']['status'],{'queued','running'})
        self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))
        await s.acknowledge('reply_1')
        self.assertEqual(s.instructions['T1']['status'],'active','speech does not terminate a task')
        gate.set();await s.wait_idle()
        self.assertEqual(s.jobs['tool_1']['status'],'completed')

    async def test_direct_speech_and_observation_read_can_coexist(self):
        workers=Workers();gate=workers.gates['memory_retrieve']=asyncio.Event()
        model=Model(lambda d,n:output(speech=say('The cup is blue.'),
            tools=[{'name':'memory_retrieve','arguments':{'query':'earlier book'}}]) if n==1 else output())
        s=self.session(model,workers)
        await s.submit(text='What color is the cup?',frame=frame(0))
        await until(lambda:'reply_1' in s.jobs or bool(s.skipped_turns))
        self.assertIn('reply_1',s.jobs,s.last_decision)
        self.assertIsNone(s.jobs['tool_1']['task_id'])
        await s.acknowledge('reply_1');gate.set();await s.wait_idle()
        self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))

    async def check_answer_with_other_result(self,finish_during_inference):
        class RacingWorkers(Workers):
            def __init__(self):super().__init__();self.release=asyncio.Event()
            async def run(self,kind,payload):
                self.calls.append((kind,copy.deepcopy(payload)))
                if payload['arguments']['instruction']=='slow':await self.release.wait()
                return {'text':payload['arguments']['instruction']+' result'}
        workers=RacingWorkers();holder={}
        async def respond(d,n):
            if n==1:return output(tasks=[copy.deepcopy(CHOICE)],
                tools=[call(args={'instruction':'fast'})])
            if n==2:return output(tools=[call(args={'instruction':'slow'})])
            if n==3:
                if finish_during_inference:
                    workers.release.set()
                    await until(lambda:holder['s'].jobs['tool_2']['status']=='completed')
                return output(speech=say('B',tids=['T1']))
            return output()
        model=Model(respond);s=self.session(model,workers);holder['s']=s
        await s.submit(text=QUESTION,frame=frame(0))
        await until(lambda:s.jobs['tool_1']['status']=='completed')
        self.assertEqual(len(model.calls),1)
        await s.submit(frame=frame(1))
        await until(lambda:s.jobs['tool_2']['status']=='running')
        await s.submit(frame=frame(2))
        self.assertIn('reply_1',s.jobs,s.last_decision)
        received=observation(model.calls[2]).get('jobs',[])
        self.assertFalse(any(j['id']=='tool_2' and j.get('status')=='completed' for j in received))
        answer=next(e for e in s.trace.events if e['event']=='answer_ready')
        self.assertEqual(answer['turn_id'],'r3')
        self.assertFalse(any(e['event']=='protocol_error' for e in s.trace.events))
        workers.release.set();await s.acknowledge('reply_1');await s.wait_idle()

    async def test_queued_or_running_tool_does_not_block_speech(self):
        await self.check_answer_with_other_result(False)

    async def test_unreceived_backend_completion_does_not_block_speech(self):
        await self.check_answer_with_other_result(True)


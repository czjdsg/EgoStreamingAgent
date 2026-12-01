"""Only the first delivered speech that terminates the task is submitted."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.answer_selection import first_submission,terminal_tasks
from streaming_agent.recording_eval import collect_deliveries
from streaming_agent.runtime import Session
from streaming_agent.wearable import settle
from .fixtures_react import Model,Workers,frame


def reply(text,terminal=False,tid='q1',uid='u1'):
    return {'kind':'answer','status':'ready','task_id':tid,'task_revisions':{tid:1},
        'termination_task_ids':[tid] if terminal else [],'source_input_ids':[uid],
        'video_time':0,'result':{'text':text}}


class Queue:
    def __init__(self,jobs):
        self.jobs=copy.deepcopy(jobs);self.receipts={};self.last_decision=None
        for ident,job in self.jobs.items():job['id']=ident
        self.config=SimpleNamespace(max_result_turns=16)
    async def wait_idle(self,timeout,*,include_tools=True):return True
    async def acknowledge(self,jid):
        self.jobs[jid]['status']='delivered';self.receipts[jid]=True


class TerminalSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_progress_is_not_joined_and_later_speech_cannot_replace_submission(self):
        queue=Queue({'reply_1':reply('A'),'reply_2':reply('B',True),'reply_3':reply('C',True)})
        answer=await settle(queue,10,terminal_only=True)
        self.assertEqual(answer,['B']);self.assertEqual(len(queue.receipts),3)
        self.assertEqual(first_submission(queue)['text'],'B')

    async def test_mixed_legacy_and_new_receipts_use_one_comparable_order(self):
        queue=Queue({'reply_201':reply('C',True),'reply_200':reply('B',True)})
        for job in queue.jobs.values():job['status']='delivered'
        queue.jobs['reply_201']['delivery_index']=101
        queue.receipts={'reply_201':True,'reply_200':True}
        self.assertEqual(first_submission(queue)['text'],'B')

    async def test_progress_without_termination_is_empty_submission(self):
        queue=Queue({'reply_1':reply('A')})
        self.assertEqual(await settle(queue,10,terminal_only=True),[])
        self.assertIsNone(first_submission(queue))

    async def test_checkpoint_dictionary_key_order_does_not_change_first_answer(self):
        queue=Queue({'reply_10':reply('C',True),'reply_2':reply('B',True)})
        for ident in queue.jobs:queue.jobs[ident]['status']='delivered'
        queue.receipts={'reply_10':True,'reply_2':True}
        self.assertEqual(first_submission(queue)['text'],'B')

    async def test_source_filter_does_not_take_a_different_questions_answer(self):
        queue=Queue({'reply_1':reply('A',True,'old','u1'),'reply_2':reply('B',True,'current','u2')})
        self.assertEqual(await settle(queue,10,terminal_only=True,source_input_ids={'u2'}),['B'])

    async def test_continuous_tasks_keep_all_delivered_speech(self):
        queue=Queue({'reply_1':reply('first'),'reply_2':reply('second')})
        self.assertEqual(await settle(queue,10),['first','second'])

    async def test_recording_question_locks_only_terminal_turn_and_keeps_other_deliveries(self):
        queue=Queue({'reply_1':reply('A'),'reply_2':reply('B',True),'reply_3':reply('C',True)})
        await settle(queue,10)
        queue.inputs={'u1':{'video_time':0}}
        queue.instructions={'q1':{'status':'completed','mode':'choice','source_input_ids':['u1']}}
        predictions={'question':{'answer':'','answer_format':'mcq','option_labels':['A','B','C'],'status':'presented','deliveries':[]}}
        self.assertEqual(collect_deliveries(queue,set(),{'u1':'question'},predictions),[])
        row=predictions['question']
        self.assertEqual(row['answer'],'B');self.assertEqual(row['final_receipt_id'],'reply_2')
        self.assertTrue(row['answer_locked']);self.assertEqual([d['counted'] for d in row['deliveries']],[False,True,False])

    async def test_silent_termination_does_not_submit_earlier_speech(self):
        queue=Queue({'reply_1':reply('A')});await settle(queue,10)
        queue.inputs={'u1':{'video_time':0}}
        queue.instructions={'q1':{'status':'completed','mode':'choice','source_input_ids':['u1']}}
        predictions={'question':{'answer':'','answer_format':'mcq','status':'presented','deliveries':[]}}
        collect_deliveries(queue,set(),{'u1':'question'},predictions)
        self.assertEqual(predictions['question']['answer'],'')
        self.assertTrue(predictions['question']['answer_locked'])

    async def test_termination_of_another_task_is_not_a_submission(self):
        job=reply('B');job['termination_task_ids']=['other']
        self.assertEqual(terminal_tasks(job),set())


class ActualTerminalPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_later_frame_final_is_only_final_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            def respond(d,n):
                if n==1:return {'tasks':[{'op':'add','task_id':'q1','mode':'question','text':'Question'}],'speech':{'text':'A','focus':['q1']}}
                if n==2:return {'tasks':[{'op':'terminate','task_id':'q1'}],'speech':{'text':'B','focus':['q1']}}
                return {}
            session=Session('final',Model(respond),Workers(),Path(tmp),AgentConfig(observation_interval=0,profile_memory_enabled=False))
            try:
                await session.submit(text='Question',frame=frame(0))
                self.assertEqual(await settle(session,10,terminal_only=True),[])
                self.assertEqual(len(session.foreground.calls),1)
                await session.submit(frame=frame(1))
                self.assertEqual(await settle(session,10,terminal_only=True),['B'])
                self.assertEqual(session.instructions['q1']['status'],'completed')
                self.assertEqual([e['text'] for e in session.trace.events if e['event']=='answer_ready'],['A','B'])
                final=next(e for e in session.trace.events if e['event']=='answer_ready' and e['text']=='B')
                self.assertEqual(final['termination_task_ids'],['q1'])
            finally:await session.close()

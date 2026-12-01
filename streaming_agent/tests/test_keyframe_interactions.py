"""Representative-only facts and automatic last-activity continuation."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError,validate,model_contract
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from streaming_agent.window_memory import RECORD_SCHEMA
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model,frame


def fact(text='I fill the cup',reps=('f1',)):
    return {'text':text,'representative_frame_ids':list(reps)}


class KeyframeContractTests(unittest.TestCase):
    def test_interactions_require_only_text_and_representatives(self):
        shape=RECORD_SCHEMA['properties']['interactions']['items']
        self.assertEqual(set(shape['properties']),{'text','representative_frame_ids'})
        self.assertEqual(set(shape['required']),{'text','representative_frame_ids'})
        self.assertNotIn('end_activity',RECORD_SCHEMA['properties'])
        validate({'memory':[{'id':'activity_1','place':'kitchen','activity':'I cook','interactions':[fact()]}]},
            activity_memory=True,window_memory=True,require_memory=True)
        for item in [{'text':'I cook'},fact(reps=('f0','f1','f2','f3')),fact(reps=('f0','f0'))]:
            with self.subTest(item=item),self.assertRaises(ContractError):
                validate({'memory':[{'id':'activity_1','interactions':[item]}]},activity_memory=True,window_memory=True,require_memory=True)

    def test_deprecated_fields_are_not_guessed_or_taught_back_to_the_model(self):
        value={'memory':[{'id':'activity_1','end_activity':True,'interactions':[
            {**fact(),'from_frame':'f0','through_frame':'f1','ongoing':False}]}]}
        original=copy.deepcopy(value)
        parsed=validate(value,activity_memory=True,window_memory=True,require_memory=True)
        self.assertEqual(parsed['memory'],[{'id':'activity_1','interactions':[fact()]}])
        self.assertEqual(value,original)
        _,schema=model_contract({'features':{'hierarchical_memory':True,'activity_memory':True,'window_memory':True}})
        self.assertNotIn('memory',schema['properties'])


class KeyframeStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=ActivityMemory(Path(self.temp.name)/'memory')

    async def asyncTearDown(self):
        await self.store.close();self.temp.cleanup()

    def commit(self,records,start=0,end=3,op='first'):
        frames=[scene(i) for i in range(start,end+1)]
        return self.store.commit_window('s',records,frames,frames,end,op)

    def entry(self,cutoff=3,ident='activity_1'):
        graph=self.store._snapshot('s',cutoff)
        return self.store._entry(graph,graph['nodes'][ident])

    async def test_following_window_appends_facts_and_entity_views_to_same_activity(self):
        first=self.commit([{'place':'kitchen','activity':'I cook','interactions':[fact()],
            'entities':[{'name':'cup','frame_id':'f1'}]}])
        second=self.commit([{'interactions':[fact('I add water',('f5','f7'))],
            'entities':[{'name':'cup','frame_id':'f6'}]}],4,7,'next')
        self.assertEqual(first['records'][0]['activity_id'],second['records'][0]['activity_id'])
        entry=self.entry(7)
        self.assertEqual(entry['time']['video'],{'start':0,'end':7})
        self.assertFalse(entry['closed']);self.assertEqual(len(entry['interactions']),2)
        self.assertEqual(len(entry['entities']),1)
        self.assertEqual(set(entry['entities'][0]['frame_ids']),{'f1','f6'})
        for item in entry['interactions']:
            for retired in ['from_frame','through_frame','ongoing','time_range']:self.assertNotIn(retired,item)
        self.assertEqual(len(self.entry(3)['interactions']),1,'later facts are not visible in an earlier snapshot')
        self.commit([],8,11,'silent')
        self.assertEqual(self.entry(11)['time']['video'],{'start':0,'end':11})
        self.assertEqual(len(self.entry(11)['interactions']),2)
        self.assertEqual(self.store._representatives('s','interaction_1',11),['f1'])

    async def test_final_endpoint_is_not_an_end_activity_signal(self):
        self.commit([{'place':'kitchen','activity':'I cook','through_frame':'f1','end_activity':True}])
        self.assertFalse(self.entry()['closed'])
        self.assertEqual(self.entry()['time']['video'],{'start':0,'end':3})
        self.commit([{'activity':'I cook','through_frame':'f7'}],4,7,'explicit')
        self.assertEqual(self.store._current('s',7),'activity_1')
        self.commit([{'interactions':[fact('I plate food',('f9',))]}],8,11,'omitted')
        self.assertEqual(self.store._current('s',11),'activity_1')
        self.assertEqual(self.entry(11)['time']['video'],{'start':0,'end':11})

    async def test_multiple_activities_close_previous_and_continue_only_the_last(self):
        result=self.commit([{'place':'kitchen','activity':'I cook','through_frame':'f1'},
                            {'place':'dining room','activity':'I set the table','through_frame':'f2'}])
        self.assertEqual([r['activity_id'] for r in result['records']],['activity_1','activity_2'])
        self.assertTrue(self.entry(3,'activity_1')['closed'])
        self.assertFalse(self.entry(3,'activity_2')['closed'])
        self.assertEqual(self.entry(3,'activity_2')['time']['video'],{'start':2,'end':3})
        self.commit([{'interactions':[fact('I put down the cup',('f5',))]}],4,7,'continue')
        self.assertEqual(self.store._current('s',7),'activity_2')
        self.assertEqual(self.entry(7,'activity_2')['time']['video'],{'start':2,'end':7})

    async def test_nonfinal_boundary_and_parent_evidence_ownership_are_still_checked(self):
        for records in [[{'place':'a','activity':'I cook'},{'activity':'I eat'}],
            [{'place':'a','activity':'I cook','through_frame':'f1'},
             {'activity':'I eat','interactions':[fact(reps=('f1',))]}]]:
            with self.subTest(records=records),self.assertRaises(ValueError):self.commit(records)
            self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0],0)

    async def test_reused_caption_and_evidence_update_same_fact_without_duplication(self):
        self.commit([{'place':'kitchen','activity':'I cook','interactions':[fact()]}])
        self.commit([{'interactions':[fact(reps=('f1','f6'))]}],4,7,'update')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_interactions').fetchone()[0],1)
        self.assertEqual(self.store._representatives('s','interaction_1',3),['f1'])
        self.assertEqual(self.store._representatives('s','interaction_1',7),['f1','f6'])
        self.commit([{'interactions':[fact(reps=('f9',))]}],8,11,'another-occurrence')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_interactions').fetchone()[0],2)

    async def test_inspect_and_expand_return_representatives_then_nearby_activity_context(self):
        self.commit([{'place':'kitchen','activity':'I cook','interactions':[fact(reps=('f1','f5'))]}],0,7)
        with patch.object(self.store,'_frame',wraps=self.store._frame) as io:
            inspect=await self.store.inspect('s',{'interaction_id':'interaction_1'},7)
        self.assertEqual(inspect['returned_frame_ids'],['f1','f5']);self.assertEqual(io.call_count,2)
        self.assertNotIn('ongoing',inspect['interaction']);self.assertNotIn('time',inspect['interaction'])
        expanded=await self.store.expand('s',{'interaction_id':'interaction_1','limit':4},7,exclude_frame_ids=['f1','f5'])
        self.assertEqual(expanded['selection'],'near_representatives')
        self.assertEqual(expanded['returned_frame_ids'],['f0','f2','f4','f6'])
        self.assertNotIn('time',expanded)


class KeyframeRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_successive_reviews_receive_current_activity_and_append_new_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=AgentConfig(context_frame_budget=2,input_buffer_frames=1,observation_interval=0,
                hierarchical_memory_enabled=True,structured_handoff_enabled=True,profile_memory_enabled=False)
            workers=Workers({'runtime':vars(config)},Path(tmp)/'memory')
            def respond(data,n):
                boundary = data.get('review_range', {}).get('through_frame')
                if boundary == 'f1':
                    return {'records':[{'id':'activity_1','place':'kitchen','activity':'I prepare tea','interactions':[fact()]}]}
                if boundary == 'f3':
                    return {'records':[{'id':'activity_1','interactions':[fact('I pour water',('f3',))]}]}
                return {}
            model=Model(respond);session=Session('s',model,workers,Path(tmp)/'trace',config)
            try:
                for t in range(4):await session.submit(frame=frame(t));await session.wait_idle()
                self.assertEqual(session.last_decision['status'],'ok',session.last_decision)
                self.assertEqual(len(model.calls),4)
                self.assertEqual(len(model.memory_calls),2)
                latest=json.loads(model.memory_calls[-1][-1]['content'][0]['text'])
                self.assertEqual(latest['recorded_activity']['active_id'],'activity_1')
                current=latest['recorded_activity']['activities'][0]
                self.assertEqual(current['id'],'activity_1')
                self.assertEqual(len(current['interactions']),1)
                self.assertNotIn('interaction',current)
                graph=workers.memory._snapshot('s',3)
                self.assertEqual(graph['nodes']['activity_1']['time_range'],[0,3])
                self.assertEqual(len(graph['nodes']['activity_1']['children']),2)
                self.assertFalse(graph['nodes']['activity_1']['closed'])
                self.assertFalse(any(e['event']=='protocol_error' for e in session.trace.events))
            finally:await session.close();await workers.close()

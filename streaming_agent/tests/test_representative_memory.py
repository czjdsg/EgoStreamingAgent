"""Representative selection is model-owned; expansion reads only selected images."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from streaming_agent.real_time import epoch
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, frame


def interaction(first, last, reps=(), **extra):
    return {'text':'I assemble a cup holder','representative_frame_ids':[f'f{i}' for i in reps],**extra}


class RepresentativeMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=ActivityMemory(self.root/'memory',k=1)

    async def asyncTearDown(self):
        await self.store.close();self.temp.cleanup()

    def commit(self, first=0, last=119, reps=(0,60,119), *, records=None, op='window', capture_times=None):
        fs=[scene(i) for i in range(first,last+1)]
        records=records if records is not None else [{'place':'workshop','activity':'I assemble a holder',
            'interactions':[interaction(first,last,reps)],'entities':[{'name':'cup','frame_id':f'f{first+1}'}]}]
        return self.store.commit_window('s',records,fs,fs,float(last),op,capture_times)

    async def test_inspect_returns_exact_model_choices_and_only_reads_those_files(self):
        self.commit()
        with patch.object(self.store,'_frame',wraps=self.store._frame) as read:
            result=await self.store.inspect('s',{'interaction_id':'interaction_1'},119,known_ids=['interaction_1'])
        self.assertEqual(result['returned_frame_ids'],['f0','f60','f119'])
        self.assertEqual(read.call_count,3)
        self.assertEqual(result['interaction']['frame_count'],3)
        self.assertNotIn('time',result['interaction'])
        self.assertNotIn('entries',result);self.assertNotIn('place',result['interaction'])
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM frames').fetchone()[0],120)

    async def test_retrieve_returns_complete_semantics_without_enumerating_every_frame(self):
        self.commit()
        value=await self.store.search('s',cutoff=119,arguments={'activity':'assemble'})
        entry=value['entries'][0]
        self.assertEqual(entry['frame_count'],120);self.assertNotIn('frame_ids',entry)
        self.assertEqual(entry['interactions'][0]['representative_frame_ids'],['f0','f60','f119'])
        self.assertNotIn('frame_ids',entry['interactions'][0]);self.assertNotIn('frames',value)

    async def test_expansion_is_near_representatives_unseen_and_bounded_before_io(self):
        self.commit();seen=['f0','f60','f119']
        with patch.object(self.store,'_frame',wraps=self.store._frame) as read:
            result=await self.store.expand('s',{'interaction_id':'interaction_1'},119,exclude_frame_ids=seen)
        self.assertEqual(read.call_count,8);self.assertEqual(len(result['frames']),8)
        ids=result['returned_frame_ids'];self.assertEqual(ids[0],'f1');self.assertEqual(ids[-1],'f118')
        self.assertEqual(result['selection'],'near_representatives')
        self.assertEqual(ids,['f1','f2','f58','f59','f61','f62','f117','f118'])
        self.assertFalse(set(ids)&set(seen));self.assertEqual(result['remaining_frame_count'],109)
        again=await self.store.expand('s',{'interaction_id':'interaction_1'},119,exclude_frame_ids=seen+ids)
        self.assertFalse(set(again['returned_frame_ids'])&set(seen+ids))
        self.assertNotIn('evidence_frame_ids',result)

    async def test_expansion_supports_narrow_relative_time_and_honors_context_budget(self):
        self.commit()
        result=await self.store.expand('s',{'interaction_id':'interaction_1','limit':32,
            'time':{'relative':{'start_ago':'PT100S','end_ago':'PT90S'}}},119,image_budget=4)
        self.assertEqual(len(result['frames']),4)
        self.assertEqual(result['frames'][0]['video_time'],19)
        self.assertEqual(result['frames'][-1]['video_time'],22)
        self.assertEqual(result['frames_in_range'],11)

    async def test_absolute_time_expansion_uses_harness_clock(self):
        await self.store.close();self.store=ActivityMemory(self.root/'clocked',real_time_enabled=True,clock_source='simulated')
        start=epoch('2026-01-01T08:00:00+08:00')
        self.commit(capture_times={f'f{i}':start+i for i in range(120)})
        result=await self.store.expand('s',{'interaction_id':'interaction_1','limit':32,'time':{'absolute':{
            'start':'2026-01-01T08:00:20+08:00','end':'2026-01-01T08:00:25+08:00'}}},119)
        self.assertEqual(result['returned_frame_ids'],[f'f{i}' for i in range(20,26)])

    async def test_representatives_replace_causally_and_continuation_keeps_the_selection(self):
        self.commit(0,3,(1,))
        self.commit(4,7,records=[{'interactions':[interaction(0,7,(1,6))]}],op='next')
        self.assertEqual(self.store._representatives('s','interaction_1',3),['f1'])
        self.assertEqual(self.store._representatives('s','interaction_1',7),['f1','f6'])
        self.commit(8,9,records=[],op='continue')
        state=self.store.recording_state('s',9,representatives_only=True)['activity']['last_interaction']
        self.assertEqual(state['id'],'interaction_1')
        self.assertEqual(state['representative_frame_ids'],['f1','f6'])
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_interactions').fetchone()[0],1)

    async def test_bad_references_are_atomic_and_no_more_than_three_are_allowed(self):
        for reps in ([0,1,2,3],[0,0],[0,9]):
            with self.subTest(reps=reps),self.assertRaises(ValueError):self.commit(0,3,reps)
            self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0],0)
        fs=[scene(i) for i in range(4)]
        bad=[{'place':'room','activity':'I prepare','through_frame':'f1'},
             {'activity':'I work','interactions':[interaction(2,3,(0,))]}]
        with self.assertRaisesRegex(ValueError,'must belong to this activity'):
            self.store.commit_window('s',bad,fs,fs,3,'outside')

    async def test_repairs_identify_the_bad_endpoint_and_actual_next_activity_start(self):
        fs=[scene(i) for i in range(4)]
        with self.assertRaises(ValueError) as caught:self.store._reference('s','f4',fs,3)
        self.assertIn("'f4'",str(caught.exception));self.assertIn('f3 (3s)',str(caught.exception))
        records=[{'place':'room','activity':'I prepare','through_frame':'f1'},
                 {'activity':'I assemble','interactions':[interaction(2,3,(1,))]}]
        with self.assertRaises(ValueError) as caught:self.store.commit_window('s',records,fs,fs,3,'boundary')
        self.assertIn("first owned frame 'f2'",str(caught.exception))
        self.assertIn('NEXT observed frame',str(caught.exception))

    async def test_empty_and_historical_missing_representatives_do_not_invent_keyframes(self):
        self.commit(0,3,())
        result=await self.store.inspect('s',{'interaction_id':'interaction_1'},3)
        self.assertEqual(result['frames'],[]);self.assertEqual(result['remaining_frame_count'],4)
        self.assertEqual(len((await self.store.expand('s',{'interaction_id':'interaction_1'},3))['frames']),4)
        fs=[scene(i) for i in range(4,8)]
        old={'text':'Legacy fact','from_frame':'f4','through_frame':'f7'}
        self.store.commit_turn('s',[({'interactions':[old]},'legacy')],fs,fs,7)
        self.assertEqual((await self.store.inspect('s',{'interaction_id':'interaction_2'},7))['frames'],[])

    async def test_entity_inspection_selects_only_its_cited_view(self):
        self.commit(0,3,(1,))
        self.commit(4,7,records=[{'activity':'I carry the cup','entities':[{'name':'cup','frame_id':'f6'}]}],op='next')
        result=await self.store.inspect('s',{'entity_id':'entity_1'},7)
        self.assertEqual(result['returned_frame_ids'],['f6']);self.assertNotIn('entries',result)
        older=await self.store.inspect('s',{'entity_id':'entity_1','frame_id':'f1'},7)
        self.assertEqual(older['returned_frame_ids'],['f1'])
        with self.assertRaisesRegex(ValueError,'recorded reference'):
            await self.store.inspect('s',{'entity_id':'entity_1','frame_id':'f5'},7)

    async def test_current_context_dedup_and_deferred_images_are_explicit(self):
        self.commit()
        result=await self.store.inspect('s',{'interaction_id':'interaction_1'},119,image_budget=1,exclude_frame_ids=['f60'])
        self.assertEqual(result['returned_frame_ids'],['f0'])
        self.assertEqual(result['already_visible_frame_ids'],['f60'])
        self.assertEqual(result['deferred_frame_ids'],['f119'])

    async def test_higher_levels_arbitrary_frames_guessed_ids_and_future_ids_are_rejected(self):
        self.commit(0,3,(1,))
        for args in [{'entry_ids':['activity_1']},{'frame_ids':['f1']},{'interaction_id':'activity_1'},
                     {'interaction_id':'interaction_1','entity_id':'entity_1'}]:
            with self.subTest(args=args),self.assertRaises(ValueError):await self.store.inspect('s',args,3)
        with self.assertRaises(ValueError):await self.store.inspect('s',{'interaction_id':'interaction_1'},2)
        with self.assertRaises(ValueError):await self.store.inspect('s',{'entity_id':'entity_1'},3,known_ids=[])
        with self.assertRaises(ValueError):await self.store.expand('s',{'interaction_id':'interaction_1','limit':129},3)

    @unittest.skip('Retired requirement for writing instructions in the ordinary prompt; only the independent writer exposes that contract.')
    def test_live_contract_requires_explicit_representative_selection(self):
        value={'memory':[{'id':'activity_1','place':'room','activity':'I work','interactions':[interaction(0,3,(0,3))]}]}
        validate(value,activity_memory=True,window_memory=True,require_memory=True)
        missing=copy.deepcopy(value);missing['memory'][0]['interactions'][0].pop('representative_frame_ids')
        with self.assertRaises(ContractError):validate(missing,activity_memory=True,window_memory=True,require_memory=True)
        prompt,schema=model_contract({'features':{'hierarchical_memory':True,'activity_memory':True,'window_memory':True}})
        names={t['properties']['name']['const'] for t in schema['properties']['tools']['items']['oneOf']}
        self.assertNotIn('memory_expand',names);self.assertIn('representative_frame_ids',prompt)


class RepresentativeRuntimeTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skip('Retired combined writer/ordinary call order and an ID-free activity patch; v30 separates the writer and requires activity IDs.')
    async def test_same_turn_retirement_does_not_hide_images_from_the_next_tool_result(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            cfg=AgentConfig(input_buffer_frames=1,context_frame_budget=2,observation_interval=0,
                hierarchical_memory_enabled=True,structured_handoff_enabled=True,profile_memory_enabled=False)
            workers=Workers({'runtime':vars(cfg)},root/'memory')
            def respond(d,n):
                if n==2:return {'memory':[{'id':'activity_1','place':'room','activity':'I assemble a holder','interactions':[interaction(0,1,(1,))]}]}
                if n==4:return {'memory':[{'interactions':[interaction(0,3,(3,))]}],
                    'tools':[{'name':'memory_inspect','arguments':{'interaction_id':'interaction_1'}}]}
                return {}
            model=Model(respond);s=Session('s',model,workers,root/'trace',cfg)
            try:
                for t in range(4):await s.submit(frame=frame(t));await s.wait_idle()
                self.assertEqual(s.last_decision['status'],'ok',s.last_decision)
                self.assertEqual(len(model.calls),5)
                last=json.loads(model.calls[-1][-1]['content'][0]['text'])
                self.assertTrue(last['resume']);self.assertIn('memory_state',last)
                self.assertEqual(s.prompt.frame_ids(),{'f1'})
                self.assertEqual(len([e for e in s.trace.events if e['event']=='memory_turn_committed']),2)
            finally:await s.close();await workers.close()

"""Place/activity updates, automatic frame retention and harness-owned timing."""
import copy,json,tempfile,unittest
import httpx
from pathlib import Path

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_protocol import validate,model_contract,ContractError
from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from streaming_agent.real_time import CaptureClock,epoch,duration_seconds,memory_time_window
from streaming_agent.settings import resolve_settings
from .fixtures_egocentric_memory import scene
from .fixtures_react import frame


class ActivityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=ActivityMemory(Path(self.temp.name)/'evidence')

    async def asyncTearDown(self):
        await self.store.close();self.temp.cleanup()

    def commit(self,patch,first,last,op='op1'):
        frames=[scene(t) for t in range(first,last+1)]
        records=[(patch,op)] if patch is not None else []
        return self.store.commit_turn('s',records,frames,frames,float(last))

    async def test_interaction_range_and_entity_frame_are_resolved_by_harness(self):
        r=self.commit({'place':'bathroom','activity':'replace the rod',
            'interactions':[{'text':'I detached the old rod.','from_frame':'f1','through_frame':'f3'}],
            'entities':[{'name':'old rod','frame_id':'f2'}]},0,3)[0]
        g=self.store._snapshot('s',3);interaction=g['nodes'][r['interaction_ids'][0]];entity=g['entities'][r['entity_ids'][0]]
        self.assertEqual(interaction['time_range'],[1,3]);self.assertEqual(interaction['frame_ids'],['f1','f2','f3'])
        self.assertEqual(entity['frame_ids'],['f2']);self.assertEqual(r['time_owner'],'harness')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM frames').fetchone()[0],4)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM frames WHERE vector IS NOT NULL').fetchone()[0],0)

    async def test_no_update_retains_activity_and_automatically_archives_all_frames(self):
        self.commit({'place':'kitchen','activity':'prepare dinner'},0,3)
        self.commit(None,4,7)
        g=self.store._snapshot('s',7);a=next(n for n in g['nodes'].values() if n['kind']=='activity')
        self.assertEqual(a['time_range'],[0,7]);self.assertEqual(len(a['frame_ids']),8)
        self.assertEqual(a['children'],[])

    async def test_change_and_refinement_preserve_earlier_prefix(self):
        self.commit({'place':'store','activity':'shopping'},0,3)
        self.commit({'place':'car','activity':'driving',
            'interactions':[{'text':'I leave in my car.','from_frame':'f5','through_frame':'f7'}]},4,7,'op2')
        before=self.store._snapshot('s',3);after=self.store._snapshot('s',7)
        self.assertEqual(len(before['nodes']),1)
        acts=[n for n in after['nodes'].values() if n['kind']=='activity']
        self.assertEqual([a['time_range'] for a in acts],[[0,4],[5,7]])
        current=self.store.recording_state('s',7)['activity']['id']
        self.commit({'activity':'driving home','refine_activity':True},8,8,'op3')
        self.assertEqual(self.store.recording_state('s',8)['activity']['id'],current)
        self.assertEqual(self.store.recording_state('s',7)['activity']['label'],'driving')

    async def test_image_payloads_timestamps_and_old_layers_rejected(self):
        for field,value in [('time',1),('start',0),('frame_id','f0'),('phase','prep'),('action','take rod'),('note','detail'),('bbox_1000',[0,0,100,100])]:
            with self.subTest(field=field),self.assertRaises(ContractError):
                validate({'memory':[{'place':'bathroom','activity':'replace rod',field:value}]},activity_memory=True)
        prompt,schema=model_contract({'features':{'hierarchical_memory':True,'activity_memory':True}})
        self.assertNotIn('keyframe_write',[b['properties']['name']['const'] for b in schema['properties']['tools']['items']['oneOf']])
        self.assertNotIn('phase',schema['properties']['memory']['items']['properties'])
        self.assertNotIn('"query":',prompt)

    async def test_invalid_evidence_rolls_back_and_receipt_is_idempotent(self):
        patch={'place':'room','activity':'clean','entities':[{'name':'cup','frame_id':'f9'}]}
        with self.assertRaises(ValueError):self.commit(patch,0,3)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0],0)
        patch['entities'][0]['frame_id']='f2'
        a=self.commit(patch,0,3);b=self.commit(patch,0,3)
        self.assertEqual(a,b);self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_mentions').fetchone()[0],1)

    async def test_current_window_hidden_and_old_entity_returns_its_source(self):
        self.commit({'place':'room','activity':'sorting items','entities':[{'name':'red cup','frame_id':'f2'}]},0,3)
        hidden=await self.store.search('s',cutoff=3,arguments={'entity':'red cup'},archive_cutoff=None)
        self.assertEqual(hidden['entries'],[])
        result=await self.store.search('s',cutoff=7,arguments={'entity':'red cup'},archive_cutoff=3)
        self.assertNotIn('frames',result)
        entry=result['entries'][0]
        self.assertEqual(entry['activity'],'sorting items')
        self.assertEqual(entry['entities'][0]['frame_ids'],['f2'])
        self.assertEqual(set(entry['field_scores']),{'entity'})
        detail=await self.store.inspect('s',{'entity_id':entry['entities'][0]['id']},7,archive_cutoff=3)
        self.assertEqual(detail['returned_frame_ids'],['f2']);self.assertEqual(detail['entity']['name'],'red cup')

    async def test_all_fields_sum_and_time_filter_preserves_complete_entry(self):
        self.commit({'place':'kitchen','activity':'prepare tea',
            'interactions':[{'text':'I filled the cup.','from_frame':'f1','through_frame':'f3','representative_frame_ids':['f1','f3']}],
            'entities':[{'name':'red cup','frame_id':'f2'}]},0,3)
        result=await self.store.search('s',cutoff=3,arguments={'interaction':'cup','entity':'cup','time':{'relative':{'start_ago':'PT1S','end_ago':'PT1S'}}},archive_cutoff=3)
        entry=result['entries'][0]
        self.assertEqual(set(entry['field_scores']),{'interaction','entity'})
        self.assertAlmostEqual(entry['score'],sum(entry['field_scores'].values()))
        self.assertEqual(entry['time']['video'],{'start':0,'end':3})
        self.assertEqual(entry['interactions'][0]['time_range'],[1,3])
        self.assertEqual(entry['frame_count'],4);self.assertNotIn('frame_ids',entry)
        again=await self.store.search('s',cutoff=3,arguments={'interaction':'cup','entity':'cup'},archive_cutoff=3,
                                      exclude_frame_ids=['f1','f2'],exclude_observation_ids=[entry['interactions'][0]['id']])
        self.assertEqual(again['entries'],result['entries'])
        inspected=await self.store.inspect('s',{'interaction_id':entry['interactions'][0]['id']},3,archive_cutoff=3,exclude_frame_ids=['f1'])
        self.assertEqual(inspected['interaction']['representative_frame_ids'],['f1','f3'])
        self.assertEqual(inspected['returned_frame_ids'],['f3'])
        self.assertIn('f1',inspected['already_visible_frame_ids'])
        browsed=await self.store.browse('s',{'level':'activity'},3,archive_cutoff=3)
        self.assertEqual(browsed['nodes'][0]['interactions'],entry['interactions'])
        self.assertEqual(browsed['nodes'][0]['frame_count'],entry['frame_count'])

    async def test_each_field_is_embedded_and_selected_fields_change_total(self):
        await self.store.close()
        self.store=ActivityMemory(Path(self.temp.name)/'embedded',{'base_url':'http://embedding.test/v1','model':'test-embedding'})
        calls=[]
        def handler(request):
            body=json.loads(request.content);calls.append(body)
            return httpx.Response(200,json={'data':[{'embedding':[1.,0.]}]})
        await self.store.http.client.aclose()
        self.store.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.commit({'place':'kitchen','activity':'making tea','interactions':[{'text':'I fill the cup.','from_frame':'f0','through_frame':'f1'}],
                     'entities':[{'name':'cup','frame_id':'f1'}]},0,1)
        await self.store.index_pending('s',1)
        self.assertEqual(len(calls),4)
        self.assertTrue(all(block['type']=='text' for c in calls for m in c['messages'][0] for block in m['content']))
        all_fields=await self.store.search('s',cutoff=1,arguments={'place':'kitchen','activity':'tea','interaction':'fill','entity':'cup'},archive_cutoff=1)
        selected=await self.store.search('s',cutoff=1,arguments={'activity':'tea'},archive_cutoff=1)
        self.assertAlmostEqual(all_fields['entries'][0]['score'],4.)
        self.assertAlmostEqual(selected['entries'][0]['score'],1.)
        self.assertEqual(selected['entries'][0]['entities'][0]['name'],'cup')
        calls.clear()
        timed=await self.store.search('s',cutoff=1,arguments={'time':{'relative':{'start_ago':'PT1S','end_ago':'PT0S'}}},archive_cutoff=1)
        self.assertEqual(len(timed['entries']),1)
        self.assertEqual(calls,[], 'Time-only reads must never call the embedding service')
        empty=await self.store.search('s',cutoff=1,arguments={'entity':'cup','time':{'relative':{'start_ago':'PT1H','end_ago':'PT30M'}}},archive_cutoff=1)
        self.assertEqual(empty['entries'],[])
        self.assertEqual(calls,[], 'Time must narrow candidates before any text vector call')

    async def test_structured_conditions_match_their_own_fields_and_add(self):
        self.commit({'place':'kitchen','activity':'making tea','entities':[{'name':'red cup','frame_id':'f1'}]},0,1)
        self.commit({'place':'garden','activity':'repairing kitchen shelf','entities':[{'name':'blue cup','frame_id':'f3'}]},2,3,'op2')
        result=await self.store.search('s',cutoff=3,arguments={'place':'kitchen','entity':'red cup'})
        self.assertEqual(result['entries'][0]['place'],'kitchen')
        self.assertEqual(result['entries'][0]['score'],2.)
        self.assertEqual(result['entries'][1]['field_scores']['place'],0.)
        self.assertEqual(result['entries'][1]['score'],.5)
        for args in [{'query':'cup'}, {'entity':'cup','fields':['entity']}, {'time_range':{'start':0}}]:
            with self.assertRaises(ValueError):await self.store.search('s',cutoff=3,arguments=args)

    async def test_relative_time_uses_current_observation_not_archive_cutoff(self):
        self.commit({'place':'kitchen','activity':'make tea'},0,3)
        self.commit({'place':'car','activity':'driving'},4,7,'op2')
        result=await self.store.search('s',cutoff=10,arguments={'time':{'relative':{'start_ago':'PT8S','end_ago':'PT8S'}}},archive_cutoff=3)
        self.assertEqual(result['resolved_time']['start'],2)
        self.assertEqual(result['entries'][0]['activity'],'make tea')
        hidden=await self.store.search('s',cutoff=10,arguments={'time':{'relative':{'start_ago':'PT3S','end_ago':'PT0S'}}},archive_cutoff=3)
        self.assertEqual(hidden['entries'],[])

    async def test_absolute_time_lookup_and_equivalent_relative_query(self):
        await self.store.close()
        self.store=ActivityMemory(Path(self.temp.name)/'clocked',real_time_enabled=True,clock_source='simulated')
        frames=[scene(t) for t in range(4)];origin=epoch('2026-01-01T08:00:00+08:00')
        self.store.commit_turn('s',[({'place':'home','activity':'make tea'},'op')],frames,frames,3,{f['id']:origin+f['video_time'] for f in frames})
        absolute={'time':{'absolute':{'start':'2026-01-01T00:00:02Z','end':'2026-01-01T00:00:02Z'}}}
        result=await self.store.search('s',cutoff=3,arguments=absolute,archive_cutoff=3)
        relative=await self.store.search('s',cutoff=3,arguments={'time':{'relative':{'start_ago':'PT1S','end_ago':'PT1S'}}},archive_cutoff=3)
        self.assertEqual(result['entries'],relative['entries'])
        self.assertEqual(result['entries'][0]['time']['source'],'simulated')
        self.assertEqual(result['entries'][0]['time']['absolute']['start'],'2026-01-01T08:00:00+08:00')
        for spec in [{'relative':{'start_ago':'PT1M','end_ago':'PT2M'}},
                     {'absolute':{'start':'2026-01-01T00:00:00','end':'2026-01-01T00:00:03'}}]:
            with self.assertRaises(ValueError):
                await self.store.search('s',cutoff=3,arguments={'time':spec})

    async def test_time_index_versions_do_not_leak_future_growth(self):
        self.commit({'place':'home','activity':'make tea'},0,3)
        self.commit(None,4,7)
        result=await self.store.search('s',cutoff=7,arguments={'time':{'relative':{'start_ago':'PT1S','end_ago':'PT0S'}}},archive_cutoff=3)
        self.assertEqual(result['entries'],[])
        result=await self.store.search('s',cutoff=7,arguments={'time':{'relative':{'start_ago':'PT1S','end_ago':'PT0S'}}},archive_cutoff=7)
        self.assertEqual(len(result['entries']),1)

    def test_simulated_benchmark_clock_and_duration_format(self):
        config=resolve_settings({'runtime':{'hierarchical_memory_enabled':True}},benchmark='egolongqa')['runtime']
        self.assertTrue(config['real_time_injection']);self.assertEqual(config['real_time_source'],'simulated')
        clock=CaptureClock(True,True,origin=config['real_time_origin'],source='simulated')
        self.assertEqual(clock.capture(frame(10)),epoch(config['real_time_origin'])+10)
        custom_origin = '2026-02-03T08:00:00+08:00'
        ipi = resolve_settings({'runtime': {'hierarchical_memory_enabled': True,
                                            'benchmark_time_origin': custom_origin}}, benchmark='ipibench')
        self.assertEqual(ipi['runtime']['real_time_origin'], custom_origin)
        self.assertEqual(resolve_settings(ipi, benchmark='ipibench'), ipi)
        self.assertEqual(duration_seconds('PT1H30M'),5400)
        self.assertEqual(duration_seconds('P1DT2H'),93600)
        resolved=memory_time_window({'relative':{'start_ago':'PT1H','end_ago':'PT30M'}},now_video=10,now_absolute=10000)
        self.assertEqual((resolved['basis'],resolved['start'],resolved['end']),('absolute',6400,8200))
        for value in ['P1M','-PT1H','PT','P1DT','1 hour']:
            with self.assertRaises(ValueError):duration_seconds(value)

    async def test_same_interaction_can_recur_at_a_later_observed_interval(self):
        self.commit({'place':'street','activity':'walking', 'interactions':[{'text':'A bus passes me.','from_frame':'f0','through_frame':'f1'}]},0,1)
        self.commit({'interactions':[{'text':'A bus passes me.','from_frame':'f2','through_frame':'f3'}]},2,3,'op2')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_interactions').fetchone()[0],2)

    async def test_unchanged_single_frame_rounds_extend_one_interaction_with_causal_history(self):
        first=self.commit({'place':'kitchen','activity':'make dinner','interactions':[
            {'text':'I wash the vegetables.','from_frame':'f0','through_frame':'f0'}]},0,0)[0]
        for t in range(1,8):self.commit(None,t,t)
        g=self.store._snapshot('s',7);ident=first['interaction_ids'][0]
        self.assertEqual(g['nodes'][ident]['time_range'],[0,7])
        self.assertEqual(g['nodes'][ident]['through_frame'],'f7')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_interactions').fetchone()[0],1)
        self.assertEqual(self.store._snapshot('s',3)['nodes'][ident]['time_range'],[0,3])
        self.assertEqual(self.store.recording_state('s',7)['activity']['interaction']['from_frame'],'f0')
        self.commit({'interactions':[]},8,8,'close')
        self.commit(None,9,9)
        self.assertEqual(self.store._snapshot('s',9)['nodes'][ident]['time_range'],[0,7])
        self.assertTrue(self.store._snapshot('s',9)['nodes'][ident]['closed'])

    async def test_same_event_has_same_interval_in_one_and_eight_frame_batches(self):
        other=ActivityMemory(Path(self.temp.name)/'batch8')
        try:
            initial={'place':'kitchen','activity':'prepare dinner','interactions':[
                {'text':'I wash the vegetables.','from_frame':'f0','through_frame':'f0'}]}
            self.commit(initial,0,0)
            for t in range(1,11):self.commit(None,t,t)
            self.commit({'interactions':[]},11,11,'stop')
            for t in range(12,16):self.commit(None,t,t)
            frames=[scene(t) for t in range(8)];initial['interactions'][0]['through_frame']='f7'
            other.commit_turn('s',[(initial,'start')],frames,frames,7)
            frames=[scene(t) for t in range(8,16)]
            other.commit_turn('s',[({'interactions':[{'text':'I wash the vegetables.','from_frame':'f0','through_frame':'f10'}]},'end')],frames,frames,15)
            for store in [self.store,other]:
                g=store._snapshot('s',15);interactions=[n for n in g['nodes'].values() if n['kind']=='interaction']
                self.assertEqual(len(interactions),1)
                self.assertEqual(interactions[0]['time_range'],[0,10])
                self.assertEqual(interactions[0]['frame_ids'],['f'+str(t) for t in range(11)])
                self.assertTrue(interactions[0]['closed'])
        finally:await other.close()

    async def test_new_interaction_closes_previous_at_its_boundary(self):
        r=self.commit({'place':'kitchen','activity':'make dinner','interactions':[
            {'text':'I wash vegetables.','from_frame':'f0','through_frame':'f3'}]},0,3)[0]
        second=self.commit({'interactions':[{'text':'I cut vegetables.','from_frame':'f6','through_frame':'f7'}]},4,7,'next')[0]
        g=self.store._snapshot('s',7)
        self.assertEqual(g['nodes'][r['interaction_ids'][0]]['time_range'],[0,5])
        self.assertEqual(g['nodes'][second['interaction_ids'][0]]['time_range'],[6,7])

    async def test_completed_fact_is_not_extended_during_later_silence(self):
        first=self.commit({'place':'kitchen','activity':'make dinner','interactions':[
            {'text':'I put the knife down.','from_frame':'f0','through_frame':'f0','ongoing':False}]},0,0)[0]
        for t in range(1,4):self.commit(None,t,t)
        node=self.store._snapshot('s',3)['nodes'][first['interaction_ids'][0]]
        self.assertEqual(node['time_range'],[0,0]);self.assertTrue(node['closed'])

    async def test_harness_orders_same_batch_interactions_before_selecting_active_one(self):
        self.commit({'place':'kitchen','activity':'make dinner','interactions':[
            {'text':'I cut vegetables.','from_frame':'f2','through_frame':'f3'},
            {'text':'I washed vegetables.','from_frame':'f0','through_frame':'f1','ongoing':False}]},0,3)
        self.commit(None,4,4)
        g=self.store._snapshot('s',4);items=[n for n in g['nodes'].values() if n['kind']=='interaction']
        self.assertEqual([(n['label'],n['time_range']) for n in items],[('I washed vegetables.',[0,1]),('I cut vegetables.',[2,4])])

    async def test_activity_end_releases_active_state_and_next_batch_is_fully_owned(self):
        self.commit({'place':'kitchen','activity':'make tea','end_activity':True},0,1)
        self.assertIsNone(self.store.recording_state('s',1)['activity'])
        self.commit({'place':'sofa','activity':'resting'},2,3,'next')
        g=self.store._snapshot('s',3)
        acts=[n for n in g['nodes'].values() if n['kind']=='activity']
        self.assertEqual([a['time_range'] for a in acts],[[0,1],[2,3]])

    async def test_session_uses_new_schema_and_preserves_ordinary_prefix(self):
        class Model:
            def __init__(self):self.calls=[]
            async def act(self,messages):
                self.calls.append(copy.deepcopy(messages))
                return {}
        model=Model();workers=Workers({'runtime':{'hierarchical_memory_enabled':True},'background':None},Path(self.temp.name)/'worker')
        session=Session('s',model,workers,Path(self.temp.name)/'trace',AgentConfig(hierarchical_memory_enabled=True,structured_handoff_enabled=True,profile_memory_enabled=False,input_buffer_frames=1,context_frame_budget=8,observation_interval=0))
        try:
            await session.submit(frame=frame(0));await session.wait_idle()
            await session.submit(frame=frame(1));await session.wait_idle()
            self.assertEqual(len(model.calls),2)
            first=model.calls[0];second=model.calls[1]
            self.assertEqual(second[:len(first)],first)
            self.assertEqual(workers.memory.db.execute('SELECT count(*) FROM frames').fetchone()[0],2)
            self.assertTrue(session.model_settings['features']['activity_memory'])
        finally:await session.close();await workers.close()

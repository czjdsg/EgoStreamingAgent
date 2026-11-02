"""Window review timing, atomic journal commits, handoff and actual wire stability."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, frame


def observation(messages):
    return json.loads(next(m for m in reversed(messages) if m['role']=='user')['content'][0]['text'])


class WindowMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.resources=[]

    async def asyncTearDown(self):
        for s,w,m in self.resources:
            await s.close();await w.close()
            if isinstance(m,ForegroundClient):await m.close()
        self.temp.cleanup()

    def make(self,*,batch=1,budget=128,callback=None,client=None,attempts=2):
        cfg=AgentConfig(input_buffer_frames=batch,context_frame_budget=budget,
            hierarchical_memory_enabled=True,structured_handoff_enabled=True,
            profile_memory_enabled=False,observation_interval=0,max_attempts=attempts)
        path=self.root/str(len(self.resources));w=Workers({'runtime':vars(cfg)},path/'memory')
        def respond(d,n):
            if callback:return callback(d,n)
            return {'memory':[{'id':'activity_1','place':'room','activity':'I sort objects'}] if not (d.get('memory_state') or {}).get('active_id') else []} if d.get('memory_update') else {}
        m=client or Model(respond);s=Session('s',m,w,path/'trace',cfg)
        self.resources.append((s,w,m));return s,w,m

    async def feed(self,s,start,stop,batch=1,final=False):
        for t in range(start,stop,batch):
            await s.submit(frames=[frame(i) for i in range(t,min(t+batch,stop))],flush_memory=final and t+batch>=stop)
            await s.wait_idle()
            self.assertEqual(s.last_decision['status'],'ok',s.last_decision)

    async def test_exact_128_boundary_first_state_and_no_extra_foreground_call(self):
        for batch in (1,8):
            s,w,m=self.make(batch=batch)
            await self.feed(s,0,127 if batch==1 else 120,batch)
            self.assertEqual(w.memory._snapshot('s',127)['nodes'],{})
            self.assertTrue(s.memory_schedule.pending)
            for i,call in enumerate(m.calls):
                d=observation(call)
                self.assertEqual('memory_state' in d,i==0)
                self.assertNotIn('memory',json.loads(call[-1]['content'][0]['text']))
            await self.feed(s,127 if batch==1 else 120,128,batch)
            self.assertEqual(len(m.calls),128//batch)
            self.assertEqual(len(m.memory_calls), 1)
            self.assertEqual(observation(m.memory_calls[-1])['memory_update'],{'from_frame':'f0','through_frame':'f127'})
            self.assertFalse(observation(m.calls[-1]).get('memory_update'))
            self.assertFalse(s.prompt.turns);self.assertFalse(s.memory_schedule.pending)
            a=next(n for n in w.memory._snapshot('s',127)['nodes'].values() if n['kind']=='activity')
            self.assertEqual(a['time_range'],[0,127]);self.assertEqual(len(a['frame_ids']),128)
            await self.feed(s,128,128+batch,batch)
            d=observation(m.calls[-1]);self.assertTrue(d['resume']);self.assertIn('memory_state',d)
            self.assertNotIn('memory_tree',d);self.assertEqual(len(m.calls[-1]),2)
            self.assertEqual(w.memory._snapshot('s',135)['nodes'][a['id']]['time_range'],[0,127])

    async def test_final_partial_window_does_not_trigger_record_writing(self):
        s,w,m=self.make(batch=1)
        await self.feed(s,0,3,final=True)
        self.assertEqual(len(m.calls),3);self.assertTrue(s.prompt.turns)
        self.assertNotIn('memory_state',observation(m.calls[-1]))
        self.assertEqual(len(m.memory_calls), 0)
        self.assertEqual(set(s.memory_schedule.pending), {'f0', 'f1', 'f2'})
        self.assertEqual(w.memory._snapshot('s',2)['nodes'], {})
        await s.close();self.assertEqual(len(m.calls),3)

    async def test_pending_window_and_reviewed_database_restore_together(self):
        s,w,m=self.make(budget=4)
        await self.feed(s,0,2)
        await s.save_checkpoint(self.root/'checkpoint/latest.json')
        restored,store,model=self.make(budget=4)
        restored.restore_checkpoint(self.root/'checkpoint/latest.json')
        self.assertIsNone(restored.memory_schedule.interval)
        self.assertEqual(set(restored.memory_schedule.pending),{'f0','f1'})
        self.assertEqual(store.memory._snapshot('s',1)['nodes'],{})
        await self.feed(restored,2,4)
        self.assertEqual(len(model.calls),2)
        self.assertEqual(len(store.memory._snapshot('s',3)['_frame_times']),4)

    async def test_exhausted_boundary_error_is_explicit_and_next_window_continues(self):
        s,w,m=self.make(budget=2,callback=lambda d,n:{'memory':[{'id':'activity_1','place':'room','activity':'I read','entities':[{'name':'cup','frame_id':'invented'}]}]} if d.get('memory_update') else {})
        await s.submit(frame=frame(0));await s.wait_idle()
        await s.submit(frame=frame(1));await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'ok')
        self.assertFalse(s.memory_schedule.pending);self.assertFalse(s.prompt.turns)
        self.assertEqual(w.memory._snapshot('s',1)['nodes'],{})
        self.assertTrue(any(e['event']=='memory_window_failed' for e in s.trace.events))
        await self.feed(s,2,3)

    async def test_journal_is_not_extended_by_unreviewed_raw_frames_and_reads_need_no_mask(self):
        s,w,m=self.make(budget=4)
        await self.feed(s,0,4)
        await self.feed(s,4,6)
        g=w.memory._snapshot('s',5);a=next(n for n in g['nodes'].values() if n['kind']=='activity')
        self.assertEqual(a['time_range'],[0,3])
        result=await w.run('memory_retrieve',{'session_id':'s','arguments':{'activity':'sort'},'video_time':5,
            'frames':[],'window_memory':True,'memory_refs':[]})
        self.assertEqual(result['entries'][0]['frame_count'],4);self.assertNotIn('frame_ids',result['entries'][0])

    async def test_multi_segment_window_atomicity_causality_and_idempotency(self):
        s,w,m=self.make(budget=4)
        fs=[frame(i).to_dict() for i in range(4)]
        patches=[{'place':'shop','activity':'I shop','through_frame':'f1',
            'interactions':[{'text':'I buy a cup','from_frame':'f0','through_frame':'f1','representative_frame_ids':['f1'],'ongoing':False}]},
            {'place':'car','activity':'I drive','entities':[{'name':'car key','frame_id':'f3'}]}]
        bad=copy.deepcopy(patches);bad[0]['entities']=[{'name':'future car key','frame_id':'f3'}]
        with self.assertRaises(ValueError):w.memory.commit_window('s',bad,fs,fs,3,'bad')
        self.assertEqual(w.memory._snapshot('s',3)['nodes'],{})
        r=w.memory.commit_window('s',patches,fs,fs,3,'win')
        self.assertEqual(w.memory.commit_window('s',patches,fs,fs,3,'win'),r)
        acts=[n for n in w.memory._snapshot('s',3)['nodes'].values() if n['kind']=='activity']
        self.assertEqual([a['time_range'] for a in acts],[[0,1],[2,3]])
        self.assertEqual(w.memory._snapshot('s',2)['nodes'],{},'whole-window knowledge is available only at commit cutoff')

    async def test_window_collections_follow_published_schema_through_actual_commit(self):
        s,w,m=self.make(budget=32)
        frames=[frame(t).to_dict() for t in range(16)]
        patch={'id':'activity_1','place':'room','activity':'I sort the scripted objects',
            'interactions':[{'text':f'SCRIPTED interaction {t}',
                'representative_frame_ids':[f'f{t}']} for t in range(10)],
            'entities':[{'name':f'SCRIPTED object {t}','frame_id':f'f{t}'} for t in range(13)]}
        validate({'memory':[patch]},window_memory=True,activity_memory=True,require_memory=True)
        # Both the partition validator and the nested storage call used to
        # silently reapply the older per-round8/12 limits.
        w.memory.activity_patch_plan('s',[patch],frames,15)
        w.memory.commit_activity_patches('s',[patch],frames,frames,15,'large-window')
        graph=w.memory._snapshot('s',15)
        activity=next(n for n in graph['nodes'].values() if n['kind']=='activity')
        self.assertEqual(len(activity['children']),10)
        self.assertEqual(len(activity['entity_ids']),13)
        with self.assertRaises(ValueError):
            w.memory.validate_call('memory_record','s',patch,frames,15)

    async def test_representative_fact_stays_stable_and_known_entity_can_cross_activities(self):
        s,w,m=self.make(budget=4)
        fs=[frame(i).to_dict() for i in range(4)]
        w.memory.commit_window('s',[{'place':'kitchen','activity':'I prepare tea',
            'interactions':[{'text':'I fill the cup','from_frame':'f0','through_frame':'f1','representative_frame_ids':['f1']}],
            'entities':[{'name':'cup','frame_id':'f1'}]}],fs[:2],fs[:2],1,'first')
        w.memory.commit_window('s',[{'through_frame':'f2',
            'interactions':[{'text':'I fill the cup','from_frame':'f0','through_frame':'f1','representative_frame_ids':['f1'],'ongoing':False}]},
            {'activity':'I drink tea','entities':[{'name':'cup','frame_id':'f1'}]}],fs,fs[2:],3,'second')
        g=w.memory._snapshot('s',3)
        self.assertEqual(g['nodes']['interaction_1']['frame_ids'],['f1'])
        self.assertEqual(g['nodes']['interaction_1']['evidence_type'],'representative_frames')
        self.assertEqual(len(g['entities']),1)
        self.assertEqual(g['entities']['entity_1']['occurrences'],['activity_1','activity_2'])
        self.assertEqual(g['nodes']['activity_2']['time_range'],[3,3])
        earlier=w.memory._entry(w.memory._snapshot('s',1),w.memory._snapshot('s',1)['nodes']['activity_1'])
        self.assertNotIn('ongoing',earlier['interactions'][0])
        result=await w.memory.search('s',cutoff=3,arguments={'activity':'drink'})
        current=next(e for e in result['entries'] if e['activity']=='I drink tea')
        self.assertEqual(current['entities'][0]['frame_ids'],['f1'])

    async def test_rejected_ordinary_turn_preserves_frames_for_boundary_review(self):
        def callback(d,n):
            if n<=2:return {'memory':[{'activity':'I invent an event'}]}
            return {'memory':[{'id':'activity_1','place':'room','activity':'I read'}]} if d.get('memory_update') else {}
        s,w,m=self.make(budget=2,callback=callback)
        await s.submit(frame=frame(0));await s.wait_idle()
        self.assertEqual(s.last_decision['status'],'skipped')
        self.assertIn('f0',s.memory_schedule.pending)
        await self.feed(s,1,2)
        self.assertEqual(set(w.memory._snapshot('s',1)['_frame_times']),{'f0','f1'})

    async def test_stable_actual_api_prefix_and_tool_receipt_has_no_memory_state(self):
        calls=[]
        def handler(request):
            body=json.loads(request.content);calls.append(body)
            data=json.loads(next(m for m in reversed(body['messages']) if m['role']=='user')['content'][0]['text'])
            value={'memory':[{'id':'activity_1','place':'room','activity':'I read'}]} if data.get('memory_update') else {'memory':[]}
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
        client=ForegroundClient({'base_url':'http://model.test/v1','model':'test','image_transport':'base64'})
        await client.chat.http.client.aclose();client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        s,w,m=self.make(budget=4,client=client)
        await self.feed(s,0,4)
        normal=[c for c in calls if 'Memory output_schema:' not in c['messages'][0]['content']]
        writers=[c for c in calls if 'Memory output_schema:' in c['messages'][0]['content']]
        self.assertEqual(len(normal),4); self.assertEqual(len(writers),1)
        self.assertTrue(all(c['messages'][0]==normal[0]['messages'][0] for c in normal))
        self.assertNotEqual(writers[0]['messages'][0],normal[0]['messages'][0])
        for a,b in zip(normal,normal[1:]):
            self.assertEqual(b['messages'][:len(a['messages'])],a['messages'])
        self.assertEqual(s.model_calls,{'foreground':4,'compaction':0,'memory':1})
        self.assertEqual(len([e for e in s.trace.events if e['event']=='memory_turn_committed']),1)

    async def test_ordinary_tool_result_does_not_repeat_active_state(self):
        def respond(d,n):
            if n==1:return {'tasks':[{'op':'add','text':'Inspect this image','mode':'question'}],
                'tools':[{'name':'image_crop','arguments':{'frame_id':'f0','bbox_1000':[0,0,1000,1000]}}]}
            return {'speech':{'text':'Done'},'tasks':[{'op':'terminate'}]}
        s,w,m=self.make(callback=respond)
        await s.submit(frame=frame(0),text='Inspect this image');await s.wait_idle()
        self.assertEqual(len(m.calls),2)
        self.assertIn('memory_state',observation(m.calls[0]))
        self.assertNotIn('memory_state',observation(m.calls[1]))
        self.assertNotIn('memory_tree',observation(m.calls[1]))
        self.assertFalse(any(e['event']=='memory_turn_committed' for e in s.trace.events))

    def test_contract_omits_memory_except_at_request_and_keeps_wire_schema_optional(self):
        validate({},window_memory=True,activity_memory=True)
        self.assertNotIn('memory',validate({'memory':[]},window_memory=True,activity_memory=True))
        with self.assertRaises(ContractError):validate({'memory':[{'activity':'I write too early'}]},window_memory=True,activity_memory=True)
        with self.assertRaises(ContractError):validate({},window_memory=True,activity_memory=True,require_memory=True)
        prompt,schema=model_contract({'features':{'hierarchical_memory':True,'activity_memory':True,'window_memory':True}})
        self.assertNotIn('memory',schema['properties'])
        self.assertNotIn('memory',schema['required'])
        self.assertIn('first-person',prompt)
        self.assertNotIn('Do not inventory',prompt)
        from streaming_agent.window_memory import review_request
        self.assertIn('Do not inventory',review_request()['instruction'])

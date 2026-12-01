"""Child search returns selected evidence under activities, without unrelated siblings."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import httpx

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.memory_schema import memory_ids
from streaming_agent.observations import model_result
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import frame


def populate(store, session='s', second=True):
    frames=[scene(i) for i in range(10)]
    store.commit_activity_patches(session,[{'id':'a1','activity':'I prepare tea','place':'kitchen',
        'interactions':[
            {'text':'I fill the red cup.','representative_frame_ids':['f1']},
            {'text':'I put the red cup on the shelf.','representative_frame_ids':['f7']},
            {'text':'I wipe the counter.','representative_frame_ids':['f8']}],
        'entities':[{'name':'red cup','frame_id':'f1'},{'name':'blue kettle','frame_id':'f2'},
                    {'name':'recipe book','frame_id':'f3'}]}],frames,frames,9,'first')
    if second:
        frames=[scene(i) for i in range(10,20)]
        store.commit_activity_patches(session,[{'id':'a2','activity':'I read a novel','place':'study',
            'interactions':[{'text':'I carry a cup upstairs.','representative_frame_ids':['f11']},
                            {'text':'I open the novel.','representative_frame_ids':['f15']}],
            'entities':[{'name':'red cup','frame_id':'f11'},{'name':'novel','frame_id':'f15'}]}],
            frames,frames,19,'second')


class FocusedRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.store=ActivityMemory(Path(self.temp.name)/'memory')
        populate(self.store)

    async def asyncTearDown(self):
        await self.store.close();self.temp.cleanup()

    async def search(self,**args):
        return await self.store.search('s',cutoff=19,arguments=args)

    async def test_entity_search_omits_unrelated_entities_and_interactions(self):
        result=await self.search(entity='cup')
        self.assertEqual([e['id'] for e in result['entries']],['a1','a2'])
        for entry in result['entries']:
            self.assertEqual([e['name'] for e in entry['entities']],['red cup'])
            self.assertNotIn('interactions',entry)
            self.assertTrue({'id','place','activity','time'}<=set(entry))
        self.assertNotIn('frames',result);self.assertFalse(result['images_attached'])
        ids=memory_ids(model_result('memory_retrieve',result))
        self.assertIn('entity_1',ids)
        self.assertNotIn('entity_2',ids);self.assertNotIn('interaction_1',ids)

    async def test_multiple_matching_interactions_are_grouped_under_one_activity(self):
        result=await self.search(interaction='cup')
        entry=result['entries'][0]
        self.assertEqual(entry['id'],'a1')
        self.assertEqual([i['text'] for i in entry['interactions']],
            ['I fill the red cup.','I put the red cup on the shelf.'])
        self.assertNotIn('entities',entry)
        self.assertEqual(entry['interactions'][1]['representative_frame_ids'],['f7'])
        self.assertEqual(sum(e['id']=='a1' for e in result['entries']),1)

    async def test_combined_child_conditions_keep_only_their_matches_and_scores(self):
        result=await self.search(place='kitchen',interaction='cup',entity='kettle')
        first,second=result['entries']
        self.assertEqual([e['name'] for e in first['entities']],['blue kettle'])
        self.assertEqual(len(first['interactions']),2)
        self.assertNotIn('entities',second)
        for entry in result['entries']:
            self.assertAlmostEqual(entry['score'],sum(entry['field_scores'].values()))
        self.assertEqual(first['field_scores'],{'place':1.,'interaction':1.,'entity':1.})

    async def test_limit_counts_child_hits_before_activity_grouping(self):
        result=await self.search(interaction='cup',limit=2)
        self.assertEqual(len(result['entries']),1)
        self.assertEqual(len(result['entries'][0]['interactions']),2)
        self.assertEqual(result['total_matches'],2)
        self.assertTrue(result['truncated'])
        full=await self.search(interaction='cup',limit=3)
        self.assertEqual(len(full['entries']),2);self.assertFalse(full['truncated'])

    async def test_parent_match_cannot_fabricate_a_matching_child(self):
        self.assertEqual((await self.search(place='kitchen',entity='screwdriver'))['entries'],[])
        self.assertEqual((await self.search(activity='tea',interaction='drive'))['entries'],[])

    async def test_activity_place_and_time_queries_keep_complete_entries(self):
        for args in [{'activity':'tea'},{'place':'kitchen'},
                     {'time':{'relative':{'start_ago':'PT19S','end_ago':'PT10S'}}}]:
            entry=(await self.search(**args))['entries'][0]
            self.assertEqual(len(entry['interactions']),3)
            self.assertEqual(len(entry['entities']),3)

    async def test_search_does_not_trim_storage_or_full_browse(self):
        before=copy.deepcopy(self.store._snapshot('s',19))
        await self.search(entity='cup',limit=1)
        self.assertEqual(self.store._snapshot('s',19),before)
        entry=(await self.store.browse('s',{'node_id':'a1'},19))['node']
        self.assertEqual(len(entry['interactions']),3);self.assertEqual(len(entry['entities']),3)

    async def test_archive_and_time_scope_apply_before_child_matching(self):
        args={'entity':'cup'}
        hidden=await self.store.search('s',cutoff=19,arguments=args,archive_cutoff=None)
        self.assertEqual(hidden['entries'],[])
        old=await self.store.search('s',cutoff=19,arguments=args,archive_cutoff=9)
        self.assertEqual([e['id'] for e in old['entries']],['a1'])
        timed=await self.search(entity='cup',time={'relative':{'start_ago':'PT9S','end_ago':'PT0S'}})
        self.assertEqual([e['id'] for e in timed['entries']],['a2'])

    async def test_shared_entity_keeps_each_activitys_own_frame_references(self):
        entries=(await self.search(entity='cup'))['entries']
        a,b=entries[0]['entities'][0],entries[1]['entities'][0]
        self.assertEqual(a['id'],b['id'])
        self.assertEqual(a['frame_ids'],['f1']);self.assertEqual(b['frame_ids'],['f11'])
        pictured=await self.store.inspect('s',{'entity_id':b['id'],'frame_id':'f11'},19)
        self.assertEqual(pictured['returned_frame_ids'],['f11'])

    async def test_explicit_order_remains_chronological_for_grouped_hits(self):
        earliest=await self.search(interaction='cup',order='earliest',limit=1)
        latest=await self.search(interaction='cup',order='latest',limit=1)
        self.assertEqual(earliest['entries'][0]['id'],'a1')
        self.assertEqual(latest['entries'][0]['id'],'a2')

    async def test_dense_positive_similarities_do_not_return_every_sibling(self):
        await self.store.close()
        self.store=ActivityMemory(Path(self.temp.name)/'embedded',
            {'base_url':'http://embedding.invalid/v1','model':'test'})
        populate(self.store,second=False)
        def embed(request):
            body=json.loads(request.content)
            text=' '.join(block.get('text','') for conversation in body['messages']
                          for message in conversation for block in message['content'])
            vector=[1.,0.] if 'cup' in text else [.8,.6] if 'kettle' in text else [.2,math.sqrt(.96)]
            return httpx.Response(200,json={'data':[{'embedding':vector}]})
        await self.store.http.client.aclose()
        self.store.http.client=httpx.AsyncClient(transport=httpx.MockTransport(embed))
        result=await self.store.search('s',cutoff=9,arguments={'entity':'cup','limit':1})
        entry=result['entries'][0]
        self.assertEqual([e['name'] for e in entry['entities']],['red cup'])
        self.assertNotIn('interactions',entry)
        self.assertTrue(result['truncated'])


class FocusedRetrievalRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_focused_receipt_reaches_model_and_entity_can_be_inspected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            cfg=AgentConfig(context_frame_budget=4,input_buffer_frames=1,observation_interval=0,
                hierarchical_memory_enabled=True,structured_handoff_enabled=True,profile_memory_enabled=False)
            workers=Workers({'runtime':vars(cfg)},root/'memory');populate(workers.memory)
            calls=[];receipts=[]
            def respond(request):
                body=json.loads(request.content);calls.append(body)
                data=json.loads(next(m for m in reversed(body['messages']) if m['role']=='user')['content'][0]['text'])
                if data.get('user'):
                    value={'tasks':[{'op':'add','task_id':'T1','text':'Find the earlier cup','mode':'question'}],
                        'tools':[{'name':'memory_retrieve','arguments':{'entity':'cup','limit':1}}]}
                else:
                    completed=[job for job in data.get('jobs',[]) if job.get('status')=='completed' and 'result' in job]
                    retrieval=next((job['result'] for job in completed if 'entries' in job['result']),None)
                    if retrieval is not None:
                        receipts.append(retrieval)
                        entity=retrieval['entries'][0]['entities'][0]
                        value={'tools':[{'name':'memory_inspect','arguments':{'entity_id':entity['id'],'frame_id':entity['frame_ids'][0]}}]}
                    elif any('entity' in job['result'] for job in completed):
                        value={'speech':{'text':'The cup was in the kitchen.','focus':['T1']},
                               'tasks':[{'op':'terminate','task_id':'T1'}]}
                    else:value={}
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
            client=ForegroundClient({'base_url':'http://model.invalid/v1','model':'test','output_format':'json_schema'})
            await client.chat.http.client.aclose()
            client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
            session=Session('s',client,workers,root/'trace',cfg)
            try:
                await session.submit(frame=frame(130),text='Find the earlier cup')
                self.assertTrue(await session.wait_idle(5))
                self.assertEqual(len(calls),1)
                await session.submit(frame=frame(131))
                self.assertTrue(await session.wait_idle(5))
                self.assertEqual(len(calls),2)
                await session.submit(frame=frame(132))
                self.assertTrue(await session.wait_idle(5))
                self.assertEqual(len(calls),3)
                self.assertEqual(len(receipts),1)
                entry=receipts[0]['entries'][0]
                self.assertEqual([e['name'] for e in entry['entities']],['red cup'])
                self.assertNotIn('interactions',entry)
                self.assertNotIn('entity_2',memory_ids(receipts[0]))
                self.assertNotIn('frames',receipts[0])
                inspect=next(job for job in session.jobs.values() if job['kind']=='memory_inspect')
                self.assertEqual(inspect['status'],'completed')
                self.assertEqual(inspect['result']['returned_frame_ids'],['f1'])
                self.assertEqual(set(session.prompt.frame_ids()),{'f130','f131','f132','f1'})
                self.assertFalse(any(event['event']=='protocol_error' for event in session.trace.events))
                self.assertEqual(calls[0]['messages'][0],calls[-1]['messages'][0])
                await session.acknowledge('reply_1')
                self.assertEqual(session.instructions['T1']['status'],'completed')
            finally:
                await session.close();await workers.close();await client.close()

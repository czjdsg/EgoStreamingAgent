"""Activity originals without child records and the shared 128-image allowance."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_context import AgentConfig, PromptHistory
from streaming_agent.agent_protocol import tool_argument_issues
from streaming_agent.real_time import epoch
from streaming_agent.runtime import Session
from streaming_agent.foreground import observation_message
from streaming_agent.memory_schedule import MemorySchedule
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, frame, output


class ActivityInspectContractTests(unittest.TestCase):
    def test_activity_branch_and_image_limits_are_explicit(self):
        def issues(args, kind='memory_inspect'):
            return tool_argument_issues({'name':kind,'arguments':args},0,activity_memory=True)
        self.assertEqual(issues({'activity_id':'a1','limit':128}),[])
        self.assertEqual(issues({'interaction_id':'interaction_1','limit':128}),[])
        for args in [{'activity_id':'a1','entity_id':'entity_1'},
                     {'activity_id':'a1','interaction_id':'interaction_1'},
                     {'activity_id':'a1','frame_id':'f0'},
                     {'activity_id':'a1','limit':129}]:
            self.assertTrue(issues(args),args)
        self.assertIn('activity_id',issues({'activity_id':'a1','limit':129})[0]['hint'])

    def test_extra_image_setting_is_an_independent_nonnegative_integer(self):
        self.assertEqual(AgentConfig().extra_image_budget,128)
        self.assertEqual(AgentConfig(context_frame_budget=4,input_buffer_frames=1).extra_image_budget,128)
        self.assertEqual(AgentConfig(extra_image_budget=0).extra_image_budget,0)
        for value in [-1,1.5,True,'128']:
            with self.subTest(value=value),self.assertRaises(ValueError):AgentConfig(extra_image_budget=value)

    def test_frozen_camera_branch_does_not_spend_the_new_extra_allowance(self):
        cfg=AgentConfig(input_buffer_frames=1,context_frame_budget=256)
        history=PromptHistory(cfg)
        camera=[frame(i).to_dict() for i in range(256)]
        history.append(observation_message({'time':255},camera),{},255,[f['id'] for f in camera])
        frozen=history.fork(255)
        session=object.__new__(Session)
        session.frame_hashes={f['id']:(f['video_time'],'fixture') for f in camera}
        session.memory_schedule=MemorySchedule(None)
        self.assertEqual(session._extra_image_ids(frozen),set())
        historical=frame(0).to_dict();historical['id']='archived-original'
        frozen.append(observation_message({'time':255},[historical]),{},255,[historical['id']])
        self.assertEqual(session._extra_image_ids(frozen),{'archived-original'})
        boundary=PromptHistory(cfg);boundary.checkpoint={'cutoff':0}
        same_time=frame(0).to_dict();same_time['id']='boundary-camera'
        session.frame_hashes[same_time['id']]=(0,'fixture')
        session.memory_schedule.pending[same_time['id']]=same_time
        boundary.append(observation_message({'time':0},[camera[0],same_time]),{},0,['f0',same_time['id']])
        self.assertEqual(session._extra_image_ids(boundary),{'f0'})


class ActivityInspectStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=ActivityMemory(self.root/'memory')

    async def asyncTearDown(self):
        await self.store.close();self.temp.cleanup()

    def commit(self,patches,start=0,end=255,op='first',capture_times=None):
        frames=[scene(i) for i in range(start,end+1)]
        return self.store.commit_activity_patches('s',patches,frames,frames,end,op,capture_times)

    async def test_activity_without_children_returns_uniform_originals_and_excludes_seen(self):
        self.commit([{'id':'a1','activity':'I prepare dinner'}])
        with patch.object(self.store,'_frame',wraps=self.store._frame) as opened:
            first=await self.store.inspect('s',{'activity_id':'a1'},255,known_ids=['a1'])
        self.assertEqual(opened.call_count,32)
        self.assertEqual(len(first['frames']),32)
        self.assertEqual(first['returned_frame_ids'][0],'f0')
        self.assertEqual(first['returned_frame_ids'][-1],'f255')
        self.assertEqual(first['remaining_frame_count'],224)
        self.assertEqual(first['activity'],{'id':'a1','activity':'I prepare dinner'})
        again=await self.store.inspect('s',{'activity_id':'a1'},255,exclude_frame_ids=first['returned_frame_ids'])
        self.assertEqual(len(again['frames']),32)
        self.assertFalse(set(again['returned_frame_ids'])&set(first['returned_frame_ids']))
        self.assertEqual(again['remaining_frame_count'],192)

    async def test_inspection_and_expansion_can_read_128_and_select_before_io(self):
        self.commit([{'id':'a1','activity':'I prepare dinner','interactions':[
            {'text':'I stir soup','representative_frame_ids':['f100']}]}])
        with patch.object(self.store,'_frame',wraps=self.store._frame) as opened:
            inspected=await self.store.inspect('s',{'activity_id':'a1','limit':128},255)
        self.assertEqual(opened.call_count,128);self.assertEqual(len(inspected['frames']),128)
        with patch.object(self.store,'_frame',wraps=self.store._frame) as opened:
            expanded=await self.store.expand('s',{'interaction_id':'interaction_1','limit':128},255)
        self.assertEqual(opened.call_count,128);self.assertEqual(len(expanded['frames']),128)
        with patch.object(self.store,'_frame',wraps=self.store._frame) as opened:
            bounded=await self.store.inspect('s',{'activity_id':'a1','limit':128},255,image_budget=7)
        self.assertEqual(opened.call_count,7);self.assertEqual(len(bounded['frames']),7)

    async def test_time_filter_is_relative_to_current_observation_not_archive_end(self):
        self.commit([{'id':'a1','activity':'I prepare dinner'}])
        selected=await self.store.inspect('s',{'activity_id':'a1','time':{
            'relative':{'start_ago':'PT100S','end_ago':'PT90S'}}},300,archive_cutoff=255)
        self.assertEqual(selected['returned_frame_ids'],[f'f{i}' for i in range(200,211)])
        self.assertEqual(selected['time']['video'],{'start':200,'end':210})

    async def test_absolute_time_and_activity_ownership_are_both_enforced(self):
        await self.store.close();self.store=ActivityMemory(self.root/'clocked',real_time_enabled=True,clock_source='simulated')
        start=epoch('2026-01-01T08:00:00+08:00')
        self.commit([{'id':'a1','activity':'I cook'},
                     {'id':'a2','activity':'I eat','from_frame':'f128'}],
                    capture_times={f'f{i}':start+i for i in range(256)})
        selected=await self.store.inspect('s',{'activity_id':'a2','time':{'absolute':{
            'start':'2026-01-01T08:02:00+08:00','end':'2026-01-01T08:02:15+08:00'}}},255)
        self.assertEqual(selected['returned_frame_ids'],[f'f{i}' for i in range(128,136)])
        first=await self.store.inspect('s',{'activity_id':'a1','limit':128},255)
        self.assertEqual(first['returned_frame_ids'],[f'f{i}' for i in range(128)])

    async def test_archive_visibility_excludes_unreviewed_frames_and_future_labels(self):
        self.commit([{'id':'a1','activity':'I cook'}],0,63)
        self.commit([{'id':'a1','activity':'I prepare dinner'}],64,255,'later')
        self.store.observe_frames('s',[scene(i) for i in range(256,260)],259)
        old=await self.store.inspect('s',{'activity_id':'a1','limit':128},300,archive_cutoff=63)
        self.assertEqual(old['activity']['activity'],'I cook')
        self.assertEqual(old['returned_frame_ids'],[f'f{i}' for i in range(64)])
        latest=await self.store.inspect('s',{'activity_id':'a1','limit':128},300)
        self.assertTrue(all(f['video_time']<=255 for f in latest['frames']))
        with self.assertRaises(ValueError):await self.store.inspect('s',{'activity_id':'a1'},62)
        with self.assertRaises(ValueError):await self.store.inspect('s',{'activity_id':'a1'},300,known_ids=[])
        with self.assertRaises(ValueError):await self.store.inspect('other',{'activity_id':'a1'},300)


class ExtraImageRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_128_admission_deferred_images_and_reset_on_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg=AgentConfig(context_frame_budget=4,input_buffer_frames=1,extra_image_budget=128,
                observation_interval=0,hierarchical_memory_enabled=True,structured_handoff_enabled=True,
                profile_memory_enabled=False)
            workers=Workers({'runtime':vars(cfg)},root/'memory')
            old=[scene(i) for i in range(256)]
            workers.memory.commit_activity_patches('s',[{'id':'a1','activity':'I cook'}],old,old,255,'old')
            def respond(data,n):
                ranges={1:(0,95),2:(96,191),4:(192,255),9:(0,127)}
                if n in ranges:
                    left,right=ranges[n]
                    at=data['observation_cutoff']
                    tasks=[]
                    if n in {1,4,9}:
                        user=next(u for u in data['user_inputs'] if not u['processed'])
                        tasks=[{'op':'add','task_id':'T'+user['id'][1:],'text':user['text'],'mode':'question'}]
                    return output(tasks=tasks,tools=[{'name':'memory_inspect','arguments':{
                        'activity_id':'a1','limit':128,'time':{'relative':{
                            'start_ago':f'PT{int(at-left)}S','end_ago':f'PT{int(at-right)}S'}}}}])
                if n==5:
                    return output(tools=[{'name':'image_crop','arguments':{
                        'frame_id':'f0','bbox_1000':[100,100,900,900]}}])
                if n in {3,6,10}:
                    tid={3:'T1',6:'T2',10:'T3'}[n]
                    return output(speech='Done',focus=[tid],tasks=[{'op':'terminate','task_id':tid}])
                return output()
            model=Model(respond);session=Session('s',model,workers,root/'trace',cfg)
            session.frame_hashes.update({row['id']:(row['ts'],row['sha256'])
                for row in workers.memory.db.execute('SELECT id,ts,sha256 FROM frames')})
            session.memory_schedule.seen.update(f['id'] for f in old)
            session.prompt.checkpoint={'mode':'structured_handoff','cutoff':255,'version':1,'compacted_turns':0}
            async def settle():
                self.assertTrue(await session.wait_idle(5))
                for job in list(session.jobs.values()):
                    if job['kind']=='answer' and job['status']=='ready':await session.acknowledge(job['id'])
                self.assertTrue(await session.wait_idle(5))
            try:
                self.assertEqual(session._context_capacity(),132)
                await session.submit(frame=frame(300),text='first');await settle()
                self.assertEqual(len(model.calls),1)
                # Explicit ticks consume completed tools without spending camera capacity.
                await session.submit(video_time=300);await settle()
                self.assertEqual(len(model.calls),2)
                await session.submit(video_time=300);await settle()
                self.assertEqual(len(model.calls),3)
                self.assertEqual(len(session.prompt.frame_ids()),129)
                self.assertEqual(len(session.memory_schedule.pending),1)
                self.assertEqual(session.model_calls['memory'],0)
                reads=[j for j in session.jobs.values() if j['kind']=='memory_inspect']
                self.assertEqual(len(reads),2)
                self.assertEqual(sum(len(j.get('deferred_image_ids',[])) for j in reads),64)
                await session.submit(frame=frame(301),text='second');await settle()
                self.assertEqual(len(model.calls),4)
                await session.submit(video_time=301);await settle()
                self.assertEqual(len(model.calls),5)
                await session.submit(video_time=301);await settle()
                self.assertEqual(len(model.calls),6)
                self.assertEqual(len(session.prompt.frame_ids()),130)
                last=[j for j in session.jobs.values() if j['kind']=='memory_inspect'][-1]
                self.assertEqual(len(last['deferred_image_ids']),64)
                crop=next(j for j in session.jobs.values() if j['kind']=='image_crop')
                self.assertEqual(len(crop['deferred_image_ids']),1)
                await session.submit(frame=frame(302));await settle()
                await session.submit(frame=frame(303));await settle()
                self.assertEqual(session.model_calls['memory'],1)
                self.assertEqual(session.prompt.frame_ids(),set())
                await session.submit(frame=frame(304),text='third');await settle()
                self.assertEqual(len(model.calls),9)
                await session.submit(video_time=304);await settle()
                self.assertEqual(len(model.calls),10)
                self.assertEqual(len(session.prompt.frame_ids()),129)
                last=[j for j in session.jobs.values() if j['kind']=='memory_inspect'][-1]
                self.assertEqual(last.get('deferred_image_ids',[]),[])
                self.assertFalse(any(e['event']=='protocol_error' for e in session.trace.events))
                self.assertFalse(any(e['event']=='memory_protocol_error' for e in session.trace.events))
            finally:
                await session.close();await workers.close()

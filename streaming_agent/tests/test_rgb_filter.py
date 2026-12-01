"""RGB admission preserves temporal decisions, local details and restore state."""
import asyncio
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from streaming_agent.agent_context import AgentConfig
from streaming_agent.rgb_filter import RGBFrameFilter, RGBFilterConfig
from streaming_agent.runtime import Session
from streaming_agent.types import Frame
from .fixtures_react import Model, Workers, output


def camera(t, image=None, value=100, size=(96,64), ident=None):
    image = image or Image.new('RGB',size,(value,)*3)
    raw=io.BytesIO();image.save(raw,format='PNG')
    return Frame(ident or f'f{t}',t,'data:image/png;base64,'+base64.b64encode(raw.getvalue()).decode())


class RGBFilterTests(unittest.TestCase):
    def make(self, **changes):
        return RGBFrameFilter(RGBFilterConfig(enabled=True,**changes))

    def test_static_scene_is_filtered_but_keeps_maximum_time_gap(self):
        selector=self.make()
        decisions=[selector.decide(camera(t)) for t in range(6)]
        self.assertEqual([d['keep'] for d in decisions],[True,False,True,False,True,False])
        self.assertEqual(selector.summary()['filtered'],3)
        self.assertEqual(decisions[2]['reason'],'max_gap')

    def test_tiny_text_color_and_single_pixel_changes_are_preserved(self):
        for kind in ('digit','color','line','point'):
            with self.subTest(kind=kind):
                base=Image.new('RGB',(256,256),(100,)*3)
                changed=base.copy();draw=ImageDraw.Draw(changed)
                if kind=='digit':draw.text((120,120),'1',fill='white')
                if kind=='color':draw.rectangle((100,100,102,102),fill=(100,160,100))
                if kind=='line':draw.line((100,100,100,104),fill=(180,180,180))
                if kind=='point':draw.point((100,100),fill='white')
                selector=self.make();selector.decide(camera(0,base))
                result=selector.decide(camera(1,changed))
                self.assertTrue(result['keep'],result)

    def test_changes_across_tile_boundary_are_not_hidden(self):
        base=Image.new('RGB',(32,32),(100,)*3);image=base.copy()
        ImageDraw.Draw(image).rectangle((7,7,8,8),fill=(150,150,150))
        selector=self.make();selector.decide(camera(0,base))
        self.assertTrue(selector.decide(camera(1,image))['keep'])

    def test_portrait_input_is_not_downsampled_and_large_inputs_fail_open(self):
        base=Image.new('RGB',(300,700),(100,)*3);image=base.copy()
        ImageDraw.Draw(image).point((150,350),fill='white')
        selector=self.make();selector.decide(camera(0,base))
        result=selector.decide(camera(1,image))
        self.assertTrue(result['keep'])
        self.assertEqual(result['analysis_size'],[300,700])
        result=selector.decide(camera(2,size=(1100,1000)))
        self.assertEqual(result['reason'],'analysis_limit_keep')

    def test_slow_drift_is_measured_from_last_kept_reference(self):
        selector=self.make(max_gap_seconds=20,global_threshold=.025)
        values=[100,102,104,107]
        result=[selector.decide(camera(i,value=value)) for i,value in enumerate(values)]
        self.assertEqual([d['keep'] for d in result],[True,False,False,True])
        self.assertEqual(result[-1]['reason'],'reference_global_change')

    def test_repeated_event_is_not_global_hash_deduplicated(self):
        selector=self.make()
        result=[selector.decide(camera(i,value=v)) for i,v in enumerate((100,180,100))]
        self.assertTrue(all(d['keep'] for d in result))

    def test_small_codec_noise_can_be_filtered(self):
        selector=self.make();selector.decide(camera(0))
        self.assertFalse(selector.decide(camera(1,value=102))['keep'])

    def test_forces_geometry_decode_uncertainty_and_missing_reference(self):
        selector=self.make();selector.decide(camera(0))
        self.assertEqual(selector.decide(camera(1),force_reason='user_input')['reason'],'user_input')
        self.assertEqual(selector.decide(camera(1.1),reference_available=False)['reason'],'reference_not_visible')
        self.assertEqual(selector.decide(camera(1.2,size=(32,32)))['reason'],'geometry_change')
        invalid=Frame('invalid',1.3,'data:image/png;base64,YmFk')
        self.assertEqual(selector.decide(invalid)['reason'],'decode_error_keep')
        self.assertTrue(selector.decide(camera(1.4))['keep'])
        self.assertFalse(selector.decide(camera(1.5))['keep'])

    def test_disabled_path_never_decodes_images(self):
        selector=RGBFrameFilter()
        self.assertTrue(selector.decide(Frame('bad',0,'data:image/png;base64,YmFk'))['keep'])

    def test_restore_continues_comparisons_and_heartbeat(self):
        original=self.make()
        for t in (0,1):original.decide(camera(t))
        restored=self.make();restored.restore(original.state())
        for t in (1.5,2,3):
            a,b=original.decide(camera(t)),restored.decide(camera(t))
            self.assertEqual((a['keep'],a['reason'],a['scores']),(b['keep'],b['reason'],b['scores']))

    def test_config_validation(self):
        for value in (0,-1,float('nan'),float('inf'),True):
            with self.subTest(value=value),self.assertRaises(ValueError):
                AgentConfig(rgb_filter_max_gap_seconds=value)
        for value in (0,1.01,float('nan'),False):
            with self.subTest(value=value),self.assertRaises(ValueError):
                AgentConfig(rgb_filter_global_threshold=value)
        AgentConfig(rgb_filter_max_gap_seconds=2.5,rgb_filter_global_threshold=.03)

    def test_late_camera_frame_is_kept_without_rolling_reference_back(self):
        selector=self.make();selector.decide(camera(2))
        decision=selector.decide(camera(1,value=180))
        self.assertEqual(decision['reason'],'late_frame_keep')
        self.assertEqual(selector.reference.video_time,2)
        self.assertFalse(selector.decide(camera(3))['keep'])


class RGBRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.sessions=[]

    async def asyncTearDown(self):
        for session in self.sessions:await session.close()
        self.temp.cleanup()

    def make(self, **changes):
        cfg=AgentConfig(visual_memory_enabled=False,profile_memory_enabled=False,
                        observation_interval=0,rgb_filter_enabled=True,**changes)
        session=Session('rgb',Model(lambda d,n:output()),Workers(),
                        Path(self.temp.name)/str(len(self.sessions)),cfg)
        self.sessions.append(session);return session

    async def test_filtered_frames_keep_clock_decisions_and_raw_trace(self):
        session=self.make()
        for t in range(4):await session.submit(frame=camera(t),end_of_stream=t==3)
        self.assertEqual(len(session.foreground.calls),4)
        self.assertEqual(session.video_time,3)
        self.assertEqual(session.prompt.frame_ids(),{'f0','f2','f3'})
        self.assertEqual(set(session.frame_hashes),{'f0','f1','f2','f3'})
        raw=[e for e in session.trace.events if e['event']=='frame_observed']
        self.assertEqual(len(raw),4)
        last=json.loads(session.foreground.calls[1][-1]['content'][0]['text'])
        self.assertEqual(last['time'],1)
        self.assertFalse(last['visual_sampling']['latest_camera_frame_added'])
        self.assertFalse(any(b['type']=='image_url' for b in session.foreground.calls[1][-1]['content']))
        self.assertEqual(session.rgb_filter.last_decision['reason'],'end_of_stream')

    async def test_question_forces_current_frame_and_batched_frames_are_filtered(self):
        session=self.make(input_buffer_frames=8)
        await session.submit(frames=[camera(t) for t in range(4)],text='Look here')
        self.assertEqual(session.prompt.frame_ids(),{'f0','f2','f3'})
        self.assertEqual(session.rgb_filter.last_decision['reason'],'user_input')

    async def test_checkpoint_keeps_unseen_reference_and_counts(self):
        session=self.make()
        for t in (0,1):await session.submit(frame=camera(t))
        await session.wait_idle()
        path=Path(self.temp.name)/'checkpoint/latest.json'
        await session.save_checkpoint(path)
        restored=self.make();restored.restore_checkpoint(path)
        self.assertEqual(restored.rgb_filter.summary(),session.rgb_filter.summary())
        await restored.submit(frame=camera(1.5))
        self.assertFalse(restored.rgb_filter.last_decision['keep'])
        await restored.submit(frame=camera(2))
        self.assertEqual(restored.rgb_filter.last_decision['reason'],'max_gap')

    async def test_text_only_question_promotes_latest_filtered_raw_image(self):
        session=self.make()
        await session.submit(frame=camera(0))
        await session.submit(frame=camera(1))
        self.assertNotIn('f1',session.prompt.frame_ids())
        await session.submit(text='What is visible now?',video_time=1.5)
        self.assertIn('f1',session.prompt.frame_ids())
        self.assertEqual(session.rgb_filter.last_decision['reason'],'user_input_restore')
        self.assertEqual(session.rgb_filter.summary()['observed'],2)
        self.assertEqual(session.rgb_filter.summary()['filtered'],0)

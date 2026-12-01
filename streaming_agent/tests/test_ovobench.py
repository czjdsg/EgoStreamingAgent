import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.ovobench import observations, official_scores, load_items, run_item
from streaming_agent.choice_tasks import validate_choice_registration
from streaming_agent.checkpoints import load
from streaming_agent.types import Frame
from .fixtures_react import Model, Workers, add, call, output, say, latest_data, PNG

OFFICIAL = Path(os.environ.get('OVOBENCH_ROOT', 'data/OVO-Bench'))


class OVOTests(unittest.TestCase):
    def test_batch_size_does_not_shift_query_or_expose_future(self):
        item = {'query_time': 10.4, 'prompt': 'Is the action complete?'}
        one = observations(item, fps=1, batch=1, source_fps=29.97, nframes=1000)
        eight = observations(item, fps=1, batch=8, source_fps=29.97, nframes=1000)
        self.assertEqual([f for o in one for f in o['frames']], [f for o in eight for f in o['frames']])
        self.assertEqual([len(o['frames']) for o in eight], [8, 3])
        for plan in [one, eight]:
            self.assertEqual(plan[-1]['video_time'], 10.4)
            self.assertEqual(plan[-1]['text'], item['prompt'])
            self.assertTrue(all(o['text'] is None for o in plan[:-1]))
            self.assertTrue(all(f['source_time'] <= o['video_time'] <= 10.4 for o in plan for f in o['frames']))

    def test_video_end_does_not_invent_a_frame(self):
        plan = observations({'query_time': 10, 'prompt': '?'}, source_fps=25, nframes=250)
        frames = [f for o in plan for f in o['frames']]
        self.assertEqual(len(frames), 10)
        self.assertTrue(all(f['index'] < 250 for f in frames))
        self.assertEqual(plan[-1]['video_time'], 10)
        with self.assertRaises(ValueError):
            observations({'query_time': 11, 'prompt': '?'}, source_fps=25, nframes=250)

    @unittest.skipUnless((OFFICIAL/'ovo_bench_new.json').is_file() and (OFFICIAL/'constant.py').is_file(), 'Set OVOBENCH_ROOT for optional official-data integration tests')
    def test_released_cohort_and_choices_preserved(self):
        items = load_items(OFFICIAL/'ovo_bench_new.json', '/tmp/ovo-test-videos', OFFICIAL/'constant.py')
        self.assertEqual(len(items), 3035)
        self.assertEqual(len({r['id'] for r in items}), 3035)
        self.assertEqual(sum(r['group']=='forward' for r in items), 1567)
        rows = {r['id']: r for r in json.loads((OFFICIAL/'ovo_bench_new.json').read_text())}
        five = 0
        for item in items:
            if item['group']=='forward':
                self.assertNotIn('ground_truth', item['prompt'])
                continue
            source = rows[item['meta_id']]
            options = {chr(65+i): text for i,text in enumerate(source['options'])}
            validate_choice_registration({'task_id':'question_check','mode':'choice','text':source['question'],'options':options}, item['prompt'])
            self.assertEqual(set(item['option_labels']), set(options))
            five += len(options)==5
        self.assertEqual(five, 13)

    @unittest.skipUnless((OFFICIAL/'OVOBenchScore.py').is_file(), 'Set OVOBENCH_ROOT for optional official-data integration tests')
    def test_official_three_group_macro_not_question_micro(self):
        items, predictions = [], {}
        groups = {'backward':['EPM','ASI','HLD'], 'realtime':['OCR','ACR','ATR','STU','FPD','OJR'], 'forward':['REC','SSR','CRR']}
        for group,tasks in groups.items():
            for task in tasks:
                ident = task
                item = {'id':ident,'meta_id':len(items),'task':task,'group':group,'ground_truth':'A'}
                if task in ['SSR','CRR']:
                    item['probe']={'type':1}; text='Yes'
                elif task=='REC':
                    item['probe']={'count':2}; text='2'
                else:
                    text='A' if group=='backward' else 'B'
                items.append(item); predictions[ident]={'response':text}
        score = official_scores(items,predictions,OFFICIAL/'OVOBenchScore.py')
        self.assertEqual(score['groups']['backward']['accuracy'], 100)
        self.assertEqual(score['groups']['realtime']['accuracy'], 0)
        self.assertEqual(score['groups']['forward']['accuracy'], 100)
        self.assertAlmostEqual(score['total_accuracy'], 200/3)
        self.assertEqual(score['llm_judge'],'not_required')
        # Blank answers are wrong, while absent task types keep overall N/A.
        partial=official_scores(items[:1],{},OFFICIAL/'OVOBenchScore.py')
        self.assertEqual(partial['subtasks']['EPM']['accuracy'],0)
        self.assertIsNone(partial['total_accuracy'])


class OVOTailTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_probe_finishes_tools_and_checkpoint_resume_does_not_replay(self):
        decoded = []
        class Reader:
            fps, nframes = 1, 6
            def __init__(self, path):
                pass
            def load(self, frames):
                decoded.extend(frame['index'] for frame in frames)
                return [Frame(f"f{frame['index']}",frame['source_time'],PNG) for frame in frames]
            def close(self):
                pass
        class Client(Model):
            model, temperature = 'scripted', 1
            async def close(self):
                pass
        class ToolWorkers(Workers):
            async def close(self):
                pass
        def respond(data,n):
            fresh=next((u for u in data['user_inputs'] if not u['processed']),None)
            if fresh:
                return output(tasks=[add('Q1',text=fresh['text'])],tools=[call(args={'instruction':'First'})])
            results=[job for job in data['jobs'] if job['kind']=='delegate' and job['status']=='completed']
            if len(results)==1:return output(tools=[call(args={'instruction':'Second'})])
            if len(results)==2:return output(speech=say('A',complete=['Q1']))
            return output()
        item={'id':'query','meta_id':1,'probe_index':None,'task':'EPM','group':'backward',
            'video':'fixture.mp4','video_path':'unused','query_time':5,'prompt':'Where?\nA. Here\nB. There',
            'option_labels':['A','B'],'annotation_sha256':'fixture'}
        settings={'foreground':{'model':'scripted'},'sampling':{'fps':1},'runtime':{
            'input_buffer_frames':2,'context_frame_budget':8,'observation_interval':0,
            'hierarchical_memory_enabled':False,'structured_handoff_enabled':False}}
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);model=Client(respond);workers=ToolWorkers()
            with patch('streaming_agent.ovobench.SequentialVideo',Reader), \
                 patch('streaming_agent.ovobench.ForegroundClient',return_value=model), \
                 patch('streaming_agent.ovobench.Workers',return_value=workers):
                prediction,report=await run_item(item,settings,root/'run',minimum_free_bytes=0,timeout=None)
            self.assertEqual(report['status'],'completed',report)
            self.assertEqual(prediction['response'],'A')
            self.assertEqual(prediction['utterances'],['A'])
            self.assertEqual(report['tool_tail']['rounds'],2)
            self.assertEqual(len(workers.calls),2)
            self.assertEqual(decoded,list(range(6)))
            self.assertTrue(all(latest_data(messages)['observation_cutoff']==5 for messages in model.calls[-3:]))
            _,checkpoint=load(root/'run/checkpoints/latest.json')
            self.assertTrue(checkpoint['fields']['end_of_stream_done'])
            self.assertEqual(checkpoint['progress']['prediction']['response'],'A')
            resumed=Client(lambda data,n: (_ for _ in ()).throw(AssertionError('Replayed completed query')))
            with patch('streaming_agent.ovobench.SequentialVideo',Reader), \
                 patch('streaming_agent.ovobench.ForegroundClient',return_value=resumed), \
                 patch('streaming_agent.ovobench.Workers',return_value=ToolWorkers()):
                prediction,report=await run_item(item,settings,root/'resumed',minimum_free_bytes=0,timeout=None,
                    resume_from=root/'run/checkpoints/latest.json')
            self.assertEqual(report['status'],'completed',report)
            self.assertEqual(prediction['response'],'A')
            self.assertEqual(resumed.calls,[])
            self.assertEqual(decoded,list(range(6)))


if __name__ == '__main__':
    unittest.main()

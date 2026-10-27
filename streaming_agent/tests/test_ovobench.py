import json
import os
from pathlib import Path
import tempfile
import unittest

from streaming_agent.ovobench import observations, official_scores, load_items
from streaming_agent.choice_tasks import validate_choice_registration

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

    @unittest.skipUnless((OFFICIAL/'OVOBenchScore.py').is_file(), 'Set OVOBENCH_ROOT for optional official-evaluator integration tests')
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


if __name__ == '__main__':
    unittest.main()

import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.egolife import clock_ticks
from streaming_agent.egomemreason import load_questions, make_recording, query_tick


class EgoMemReasonTests(unittest.TestCase):
    def row(self, ident, at, wearer='A2_ALICE'):
        return {'example_id':ident,'identity':wearer,'query_time':at,
                'question':f'Question {ident}',
                'options':{k:f'full option {k}' for k in 'ABCDEFGHIJ'},
                'query_type':'Event Ordering', 'correct_answer':'PRIVATE-NEVER-INPUT'}

    def test_query_clock_matches_source_20fps_clock(self):
        self.assertEqual(query_tick('DAY2, 21:26:55'), clock_ticks('DAY2','21265500'))
        with self.assertRaises(ValueError):query_tick('DAY2, 25:00:00')

    def test_one_timeline_all_options_original_order_no_future_frames_or_private_tags(self):
        origin=clock_ticks('DAY1','11000000')
        clips=[{'relative_path':'A2_ALICE/DAY1/source.mp4','start_tick':origin,
                'end_tick':origin+200,'nframes':200}]
        rows=[self.row(3,'DAY1, 11:00:04'),self.row(1,'DAY1, 11:00:01'),
              self.row(2,'DAY1, 11:00:04'),self.row(4,'DAY1, 11:00:04','A1_JAKE')]
        recording=make_recording('A2_ALICE',rows,clips,batch=8)
        self.assertEqual([q['id'] for q in recording['questions']],['1','2','3'])
        self.assertEqual([f['video_time'] for o in recording['observations'] for f in o['frames']],list(range(5)))
        for o in recording['observations']:
            self.assertTrue(all(f['video_time']<=o['video_time'] for f in o['frames']))
        for q in recording['questions']:
            self.assertEqual(q['options'],rows[0]['options'])
            self.assertIn('J. full option J',q['text'])
        self.assertNotIn('PRIVATE',json.dumps(recording))
        self.assertNotIn('Event Ordering',json.dumps(recording))
        same=[o for o in recording['observations'] if o['video_time']==4]
        self.assertEqual(len(same),2)
        self.assertEqual(same[-1]['frames'],[])

    def test_duplicate_ids_and_missing_option_text_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'questions.jsonl';row=self.row(1,'DAY1, 11:00:01')
            p.write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Duplicate'):load_questions(p)
            row['options']['J']=' ';p.write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'options'):load_questions(p)

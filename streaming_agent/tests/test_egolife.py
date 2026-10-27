import hashlib
from pathlib import Path
import tempfile
import unittest

from streaming_agent.egolife import TimelineSource, CachedTimelineSource, clock_ticks, question_clock_ticks, make_plan, public_question, question_text


def clip(start, end):
    return {'start_tick': start, 'end_tick': end, 'nframes': end - start}


class EgoLifeTimelineTests(unittest.TestCase):
    def test_frame_suffix_is_twentieths_not_centiseconds(self):
        self.assertEqual(clock_ticks('DAY1', '11000010') - clock_ticks('DAY1', '11000000'), 10)
        self.assertEqual(clock_ticks('DAY2', '11000000') - clock_ticks('DAY1', '11000000'), 86400 * 20)
        with self.assertRaises(ValueError):
            clock_ticks('DAY1', '11000020')

    def test_first_partial_clip_keeps_one_global_grid(self):
        plan = make_plan([clip(0, 352), clip(352, 952)], 607, batch=8)
        frames = [f for o in plan['observations'] for f in o['frames']]
        self.assertEqual([f['video_time'] for f in frames], list(range(31)))
        boundary = next(f for f in frames if f['video_time'] == 18)
        self.assertEqual((boundary['clip_index'], boundary['source_frame_index']), (1, 8))
        self.assertTrue(all(f['source_clock_tick'] <= 607 for f in frames))
        self.assertEqual(plan['observations'][-1], {'video_time': 30.35, 'frames': [], 'question': True})

    def test_question_frame_overflow_matches_official_arithmetic(self):
        self.assertEqual(question_clock_ticks('DAY1', '12002750'), clock_ticks('DAY1', '12002910'))
        self.assertEqual(question_clock_ticks('DAY4', '17224020'), clock_ticks('DAY4', '17224100'))
        self.assertEqual(question_clock_ticks('DAY1', '13190414'), clock_ticks('DAY1', '13190414'))
        with self.assertRaises(ValueError):
            clock_ticks('DAY1', '12002750')

    def test_original_jpeg_cache_avoids_video_decode_and_checks_integrity(self):
        import sqlite3
        import base64
        from unittest.mock import patch
        from .fixtures_react import PNG
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = base64.b64decode(PNG.split(',', 1)[1])
            image = root / 'frame.png'
            image.write_bytes(raw)
            video = root / 'source.mp4'
            video.write_bytes(b'verified source file fixture')
            database = root / 'memory.sqlite'
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE frames(session,id,ts,path,mime,sha256)')
                db.execute('INSERT INTO frames VALUES(?,?,?,?,?,?)', ('sample', 'f0', 0, str(image), 'image/png', hashlib.sha256(raw).hexdigest()))
            db.close()
            source = CachedTimelineSource([{'path':str(video),'sha256':hashlib.sha256(video.read_bytes()).hexdigest()}], database)
            try:
                with patch.object(source.original, 'load', side_effect=AssertionError('cached frame must not decode video')):
                    result = source.load([{'id':'f0','video_time':0,'clip_index':0,'source_frame_index':0}])
                self.assertEqual(result[0].image, PNG)
                image.write_bytes(b'corrupted')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    source.load([{'id':'f0','video_time':0,'clip_index':0,'source_frame_index':0}])
            finally:
                source.close()

    def test_recording_gap_has_no_synthetic_frames_and_flushes_batch(self):
        plan = make_plan([clip(0, 80), clip(200, 400)], 300, batch=8)
        frames = [f for o in plan['observations'] for f in o['frames']]
        self.assertEqual([f['video_time'] for f in frames], [0, 1, 2, 3, 10, 11, 12, 13, 14, 15])
        self.assertEqual(plan['gaps_seconds'], [[4.0, 10.0]])
        self.assertEqual(len(plan['observations'][0]['frames']), 4)
        self.assertEqual(plan['recorded_video_seconds'], 9)

    def test_overlap_does_not_duplicate_a_sample(self):
        plan = make_plan([clip(0, 100), clip(80, 200)], 120)
        frames = [f for o in plan['observations'] for f in o['frames']]
        self.assertEqual([f['video_time'] for f in frames], list(range(7)))
        self.assertEqual(frames[4]['clip_index'], 1)
        self.assertEqual(frames[4]['source_frame_index'], 0)

    def test_question_in_gap_flushes_only_the_recorded_prefix(self):
        plan = make_plan([clip(0, 80), clip(400, 600)], 200)
        self.assertEqual(plan['frame_count'], 4)
        self.assertEqual(plan['gaps_seconds'], [[4.0, 10.0]])
        self.assertEqual(plan['observations'][-1], {'video_time': 10.0, 'frames': [], 'question': True})

    def test_boundary_question_is_in_the_last_causal_batch_once(self):
        plan = make_plan([clip(0, 200)], 140, batch=8)
        self.assertEqual(len(plan['observations']), 1)
        self.assertEqual(plan['frame_count'], 8)
        self.assertTrue(plan['observations'][0]['question'])
        self.assertEqual(plan['observations'][0]['video_time'], 7)

    def test_question_input_excludes_oracle_annotations(self):
        row = {'ID': '27', 'query_time': {'date': 'DAY1', 'time': '13545803'},
               'question': 'What was in the pot?', 'choice_a': 'egg', 'choice_b': 'whisk',
               'choice_c': 'puzzle', 'choice_d': 'bowl', 'answer': 'B',
               'target_time': {'date': 'DAY1', 'time': '13471317'},
               'reason': 'oracle-reason', 'keywords': 'oracle-keyword', 'trigger': 'oracle-trigger'}
        public = public_question(row)
        self.assertEqual(set(public), {'id', 'query_time', 'question', 'options'})
        text = question_text(public)
        self.assertEqual(text, 'What was in the pot?\nA. egg\nB. whisk\nC. puzzle\nD. bowl')
        self.assertNotIn('oracle', text)
        self.assertNotIn('13545803', text)

    def test_original_pixels_are_renamed_to_global_timeline(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            clips = []
            for index, start in enumerate((0, 100)):
                path = Path(temporary) / f'clip-{index}.mp4'
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (64, 64))
                if not writer.isOpened():
                    self.skipTest('mp4v encoder unavailable')
                for frame in range(40):
                    writer.write(np.full((64, 64, 3), 30 + 100 * index + frame, dtype=np.uint8))
                writer.release()
                clips.append({**clip(start, start + 40), 'path': str(path), 'relative_path': path.name,
                              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            source = TimelineSource(clips)
            try:
                frames = source.load([
                    {'clip_index': 0, 'source_frame_index': 20, 'id': 'f20', 'video_time': 1},
                    {'clip_index': 1, 'source_frame_index': 0, 'id': 'f100', 'video_time': 5},
                ])
                self.assertEqual([(f.id, f.video_time) for f in frames], [('f20', 1), ('f100', 5)])
                self.assertNotEqual(frames[0].sha256, frames[1].sha256)
                self.assertEqual(source.verified, {0, 1})
            finally:
                source.close()


if __name__ == '__main__':
    unittest.main()

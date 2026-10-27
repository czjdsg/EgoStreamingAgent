import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.egolife_audio import TimelineAudioSource
from streaming_agent.transcription import pcm_bytes
from streaming_agent.transcription import TranscriptionStream
from streaming_agent.trace import Trace


def clip(start, end):
    return {'start_tick': start, 'end_tick': end, 'relative_path': f'clip-{start}'}


class TimelineAudioTests(unittest.TestCase):
    def test_fractional_cutoff_and_resume_do_not_repeat_or_expose_future_samples(self):
        source = TimelineAudioSource([clip(0, 80)], 0, chunk_seconds=1)
        pcm = b'\x01\x00' * 64000
        with patch.object(source, '_decode', return_value=(0, pcm)):
            first = source.until(1.25)
            self.assertEqual([(c.start_time, c.end_time) for c in first], [(0, 1), (1, 1.25)])
            restored = TimelineAudioSource(source.clips, 0, chunk_seconds=1)
            restored.seek(source.position)
            with patch.object(restored, '_decode', return_value=(0, pcm)):
                second = restored.until(3.125)
        self.assertEqual(second[0].start_time, 1.25)
        self.assertEqual(second[-1].end_time, 3.125)
        self.assertEqual(b''.join(pcm_bytes(c) for c in first + second), pcm[:50000 * 2])

    def test_camera_gap_is_not_filled_with_silent_audio(self):
        source = TimelineAudioSource([clip(0, 20), clip(60, 80)], 0)
        with patch.object(source, '_decode', return_value=(0, b'\x02\x00' * 16000)):
            chunks = source.until(4)
        self.assertEqual([(c.start_time, c.end_time) for c in chunks], [(0, 1), (3, 4)])
        self.assertEqual(source.errors, [])

    def test_latest_clip_owns_overlap_and_encoder_padding_is_trimmed(self):
        source = TimelineAudioSource([clip(0, 80), clip(40, 100)], 0)
        with patch.object(source, '_decode', side_effect=lambda i: (0, bytes([i + 1, 0]) * 80000)):
            chunks = source.until(6)
        self.assertEqual([(c.start_time, c.end_time) for c in chunks], [(0, 2), (2, 5)])
        self.assertEqual(pcm_bytes(chunks[0]), b'\x01\x00' * 32000)
        self.assertEqual(pcm_bytes(chunks[1]), b'\x02\x00' * 48000)

    def test_decode_failure_and_short_audio_are_explicit_unavailable_intervals(self):
        source = TimelineAudioSource([clip(0, 80)], 0)
        with patch.object(source, '_decode', side_effect=ValueError('no audio track')):
            self.assertEqual(source.until(1), [])
        self.assertEqual((source.errors[0]['start_time'], source.errors[0]['end_time']), (0, 1))
        with patch.object(source, '_decode', return_value=(8000, b'\0\0' * 24000)):
            chunks = source.until(3)
        self.assertEqual([(c.start_time, c.end_time) for c in chunks], [(1, 2)])
        self.assertEqual((source.errors[-1]['start_time'], source.errors[-1]['end_time']), (2, 3))

    def test_cutoff_cannot_rewind(self):
        source = TimelineAudioSource([], 0)
        source.until(3)
        with self.assertRaisesRegex(ValueError, 'nondecreasing'):
            source.until(2)

    def test_failed_source_is_visible_to_model_and_is_not_silence(self):
        with tempfile.TemporaryDirectory() as temporary:
            client = type('Client', (), {'config': {}, 'model': 'scripted'})()
            changes = []
            stream = TranscriptionStream(client, Trace(Path(temporary), 'audio'), lambda: changes.append(True))
            stream.source_unavailable(audio_id='missing', start_time=1, end_time=2,
                error='Audio decode failed', source_clip='original.mp4')
            self.assertEqual(stream.status(2)['failed_count'], 1)
            self.assertEqual(stream.evidence(2), [])
            self.assertEqual(stream.status(1)['failed_count'], 0)
            self.assertEqual(changes, [True])

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg is required')
    def test_original_video_audio_decodes_and_verifies_its_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'sample.mkv'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                'color=c=black:s=32x32:r=20:d=2', '-f', 'lavfi', '-i',
                'sine=frequency=440:sample_rate=16000:duration=2', '-c:v', 'mpeg4',
                '-c:a', 'pcm_s16le', '-shortest', str(path)], check=True, capture_output=True)
            row = {**clip(0, 40), 'path': str(path),
                   'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            source = TimelineAudioSource([row], 0)
            chunks = source.until(1.25)
            self.assertEqual(source.errors, [])
            self.assertEqual(chunks[-1].end_time, 1.25)
            self.assertEqual(sum(len(pcm_bytes(c)) for c in chunks), 40000)
            self.assertEqual(source.verified, {0})
            bad = TimelineAudioSource([{**row, 'sha256': 'bad'}], 0)
            self.assertEqual(bad.until(1), [])
            self.assertIn('checksum', bad.errors[0]['error'])

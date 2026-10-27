import base64
import io
import tempfile
import unittest
import wave
from pathlib import Path

from streaming_agent.audio_input import CausalWavReader
from streaming_agent.replay import with_audio
from streaming_agent.transcription import pcm_bytes


class AudioInputTests(unittest.TestCase):
    def test_replay_audio_clock_query_cutoff_and_tail_preserve_all_samples(self):
        pcm = bytes(range(256)) * 425  # 3.4 s of distinguishable PCM samples.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(pcm)
            reader = CausalWavReader(path, chunk_seconds=1)
            try:
                source = [
                    {"video_time": 0},
                    {"video_time": 2},
                    {"video_time": 2.25, "text": "What was said?"},
                    {"video_time": 3.4},
                ]
                inputs = list(with_audio(source, reader))
                times = [item["video_time"] for item in inputs]
                self.assertEqual(times, sorted(times))
                audio = [item["audio"] for item in inputs if item.get("audio")]
                self.assertEqual([c.end_time for c in audio], [1, 2, 2.25, 3.25, 3.4])
                question_index = next(
                    i for i, item in enumerate(inputs) if item.get("text")
                )
                self.assertEqual(inputs[question_index - 1]["audio"].end_time, 2.25)
                self.assertEqual(b"".join(pcm_bytes(c) for c in audio), pcm)
            finally:
                reader.close()

    def test_query_boundary_flush_has_exact_causal_samples_and_no_overlap(self):
        pcm = bytes(range(256)) * 1600
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(pcm)
            reader = CausalWavReader(path)
            try:
                self.assertEqual(reader.until(4.1), [])
                chunks = reader.until(5)
                chunks += reader.until(6.00003, flush=True)
                self.assertEqual(
                    [(c.start_time, c.end_time) for c in chunks], [(0, 5), (5, 6)]
                )
                self.assertEqual(reader.until(6.00003, flush=True), [])
                chunks += reader.until(12.8)
                rebuilt = bytearray()
                for chunk in chunks:
                    with wave.open(
                        io.BytesIO(base64.b64decode(chunk.audio.split(",", 1)[1]))
                    ) as wav:
                        rebuilt.extend(wav.readframes(wav.getnframes()))
                self.assertEqual(rebuilt, pcm)
                self.assertEqual(chunks[-1].end_time, 12.8)
                with self.assertRaises(ValueError):
                    reader.until(1)
            finally:
                reader.close()

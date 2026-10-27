"""Causal chunks from a video-aligned mono PCM16/16k WAV file."""

import base64
import io
import math
import wave
from pathlib import Path

from .types import AudioChunk


class CausalWavReader:
    def __init__(self, path: str | Path, chunk_seconds=5):
        if not 0 < chunk_seconds <= 30:
            raise ValueError("Audio chunk duration must be in (0, 30]")
        self.wav = wave.open(str(path))
        if (
            self.wav.getnchannels(),
            self.wav.getsampwidth(),
            self.wav.getframerate(),
        ) != (1, 2, 16000):
            self.wav.close()
            raise ValueError("Expected video-aligned mono PCM16/16k WAV")
        self.samples = self.wav.getnframes()
        self.rate = self.wav.getframerate()
        self.chunk_samples = max(1, int(chunk_seconds * self.rate))
        self.position = 0
        self.last_cutoff = 0.0

    def until(self, cutoff, *, flush=False):
        if not math.isfinite(cutoff) or cutoff < self.last_cutoff:
            raise ValueError("Audio cutoff must be finite and nondecreasing")
        self.last_cutoff = cutoff
        # Never round up to a sample that ends after the visible cutoff.
        limit = min(self.samples, math.floor(cutoff * self.rate))
        flush = flush or limit == self.samples
        chunks = []
        while self.position < limit:
            count = min(self.chunk_samples, limit - self.position)
            if count < self.chunk_samples and not flush:
                break
            pcm = self.wav.readframes(count)
            if len(pcm) != count * 2:
                raise ValueError("Truncated audio source")
            start, end = self.position, self.position + count
            out = io.BytesIO()
            with wave.open(out, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(self.rate)
                writer.writeframes(pcm)
            chunk = AudioChunk(
                f"a{start}-{end}",
                start / self.rate,
                end / self.rate,
                "data:audio/wav;base64," + base64.b64encode(out.getvalue()).decode(),
            )
            chunks.append(chunk)
            self.position = end
        return chunks

    def close(self):
        self.wav.close()

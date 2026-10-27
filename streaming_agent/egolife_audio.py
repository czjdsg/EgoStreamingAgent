"""Causal, video-aligned PCM from EgoLife's original clip audio tracks."""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import subprocess

from .transcription import wav_url
from .types import AudioChunk


class TimelineAudioSource:
    rate = 16000

    def __init__(self, clips, origin_tick, *, chunk_seconds=8, verified=None):
        if not 0 < chunk_seconds <= 30:
            raise ValueError('Audio chunks must be in (0, 30] seconds')
        self.clips = clips
        self.starts = [(c['start_tick'] - origin_tick) * 800 for c in clips]
        if self.starts != sorted(self.starts) or len(set(self.starts)) != len(self.starts):
            raise ValueError('Audio clips must have distinct, ordered starts')
        self.ends = [(c['end_tick'] - origin_tick) * 800 for c in clips]
        self.chunk_samples = max(1, math.floor(chunk_seconds * self.rate))
        self.verified = verified if verified is not None else set()
        self.position, self.last_cutoff = 0, 0.0
        self.errors = []
        self.cached_index, self.cached_audio = None, None

    def seek(self, position):
        """Restore an acknowledged source cursor; ASR state is restored separately."""
        if type(position) is not int or position < 0:
            raise ValueError('Invalid audio checkpoint cursor')
        self.position = position
        self.last_cutoff = position / self.rate

    def _decode(self, index):
        if self.cached_index == index:
            return self.cached_audio
        clip = self.clips[index]
        path = Path(clip['path'])
        if index not in self.verified:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != clip['sha256']:
                raise ValueError('Original audio/video source checksum mismatch')
            self.verified.add(index)
        probe = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries',
             'stream=start_time', '-of', 'json', str(path)],
            capture_output=True, timeout=30, check=True)
        streams = json.loads(probe.stdout)['streams']
        if not streams:
            raise ValueError('Original clip has no audio track')
        offset = round(float(streams[0].get('start_time', 0)) * self.rate)
        decoded = subprocess.run(
            ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-i', str(path),
             '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(self.rate), '-f', 's16le', 'pipe:1'],
            capture_output=True, timeout=60, check=True)
        if len(decoded.stdout) % 2:
            raise ValueError('Truncated decoded PCM16 source')
        self.cached_index, self.cached_audio = index, (offset, decoded.stdout)
        return self.cached_audio

    def until(self, cutoff):
        if not math.isfinite(cutoff) or cutoff < self.last_cutoff:
            raise ValueError('Audio cutoff must be finite and nondecreasing')
        self.last_cutoff = cutoff
        limit = math.floor(cutoff * self.rate)
        chunks = []
        index = max(0, bisect_right(self.starts, self.position) - 1)
        while index < len(self.clips) and self.starts[index] < limit:
            # At overlaps the newest clip owns the timeline, as in the frame plan.
            end = min(self.ends[index], self.starts[index + 1] if index + 1 < len(self.clips) else limit, limit)
            start = max(self.position, self.starts[index], 0)
            if start < end:
                try:
                    offset, pcm = self._decode(index)
                    actual_start = self.starts[index] + offset
                    actual_end = actual_start + len(pcm) // 2
                    available_start, available_end = max(start, actual_start), min(end, actual_end)
                    if start < available_start:
                        self._missing(index, start, min(end, available_start), 'Audio track starts after the video interval')
                    if available_start < available_end:
                        for begin in range(available_start, available_end, self.chunk_samples):
                            stop = min(begin + self.chunk_samples, available_end)
                            raw = pcm[(begin - actual_start) * 2:(stop - actual_start) * 2]
                            chunks.append(AudioChunk(f'a{begin}-{stop}', begin / self.rate,
                                                     stop / self.rate, wav_url(raw)))
                    if max(start, actual_end) < end:
                        self._missing(index, max(start, actual_end), end, 'Audio track ends before the video interval')
                except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
                    self._missing(index, start, end, type(exc).__name__ + ': ' + str(exc))
            index += 1
        self.position = limit
        return chunks

    def _missing(self, index, start, end, reason):
        if start < end:
            self.errors.append({'audio_id': f'unavailable-{start}-{end}',
                'start_time': start / self.rate, 'end_time': end / self.rate,
                'source_clip': self.clips[index].get('relative_path', str(index)), 'error': reason})

    def close(self):
        self.cached_audio = None

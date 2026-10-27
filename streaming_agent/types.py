from __future__ import annotations

import base64
import hashlib
import io
import math
import wave
from dataclasses import asdict, dataclass

MODES = {
    "question": ("question", "on_answer"),
    "choice": ("question", "on_answer"),
    "watch_once": ("watch", "on_event"),
    "watch_repeat": ("watch", "repeat"),
    "watch_until_cancel": ("watch", "until_cancel"),
    "guidance": ("guidance", "until_done"),
}


@dataclass(frozen=True)
class Frame:
    id: str
    video_time: float
    image: str
    source_index: int | None = None
    captured_at: float | str | None = None

    def __post_init__(self):
        if (
            not isinstance(self.id, str)
            or not 1 <= len(self.id) <= 256
            or not math.isfinite(self.video_time)
            or self.video_time < 0
        ):
            raise ValueError("Frame needs an ID and a finite, nonnegative video time")
        if not self.image.startswith("data:image/") or ";base64," not in self.image:
            raise ValueError(
                "Frames must contain image data URLs; remote URLs are not resolved"
            )
        raw = base64.b64decode(self.image.split(",", 1)[1], validate=True)
        if not raw or len(raw) > 16 * 1024**2:
            raise ValueError("Frame must be nonempty and at most 16 MiB")
        if self.captured_at is not None:
            from .real_time import epoch

            object.__setattr__(self, "captured_at", epoch(self.captured_at))

    def to_dict(self):
        value = asdict(self)
        if self.captured_at is None:
            value.pop("captured_at")
        return value

    @property
    def sha256(self):
        return hashlib.sha256(base64.b64decode(self.image.split(",", 1)[1])).hexdigest()


@dataclass(frozen=True)
class AudioChunk:
    id: str
    start_time: float
    end_time: float
    audio: str

    def __post_init__(self):
        if not self.id or not all(
            math.isfinite(t) for t in (self.start_time, self.end_time)
        ):
            raise ValueError("Audio needs an ID and finite timestamps")
        if (
            not 0 <= self.start_time < self.end_time
            or self.end_time - self.start_time > 30
        ):
            raise ValueError("Audio chunks must be between zero and 30 seconds long")
        if not self.audio.startswith("data:audio/wav;base64,"):
            raise ValueError("Audio must be a base64 WAV data URL")
        raw = base64.b64decode(self.audio.split(",", 1)[1], validate=True)
        if len(raw) > 2 * 1024**2:
            raise ValueError("Audio chunk exceeds 2 MiB")
        with wave.open(io.BytesIO(raw)) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                1,
                2,
                16000,
            ):
                raise ValueError("Audio must be mono PCM16 WAV at 16000 Hz")
            duration = wav.getnframes() / wav.getframerate()
            if len(wav.readframes(wav.getnframes())) != wav.getnframes() * 2:
                raise ValueError("Audio WAV is truncated")
            if abs(duration - (self.end_time - self.start_time)) > 1 / 16000 + 1e-8:
                raise ValueError(
                    "Audio byte duration does not match its timestamp interval"
                )

    def to_dict(self):
        return asdict(self)

    @property
    def sha256(self):
        return hashlib.sha256(base64.b64decode(self.audio.split(",", 1)[1])).hexdigest()

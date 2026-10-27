"""Always-on, causal ASR input. This is not a controller-selected tool.

The portable vLLM chat endpoint decodes a growing audio prefix on every input
chunk. Results revise one bounded segment, rather than concatenating duplicate
prefixes. This is incremental input transcription, not token streaming or a
stateful/native ASR decoder. No input beyond each revision's end_time is sent.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import io
import math
import re
import time
import wave
from collections import deque

from .clients import JSONClient
from .trace import WIRE_CONTEXT
from .types import AudioChunk


def pcm_bytes(chunk):
    with wave.open(io.BytesIO(base64.b64decode(chunk.audio.split(",", 1)[1]))) as wav:
        return wav.readframes(wav.getnframes())


def wav_url(pcm):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)
    return "data:audio/wav;base64," + base64.b64encode(out.getvalue()).decode()


class ASRClient:
    def __init__(self, config):
        self.config = config
        self.model = config.get("model", "Qwen/Qwen3-ASR-1.7B")
        self.http = JSONClient(
            config["base_url"],
            api_key_env=config.get("api_key_env"),
            api_key_file=config.get("api_key_file"),
            timeout=config.get("timeout", 30),
        )
        self.slots = asyncio.Semaphore(config.get("concurrency", 4))
        if config.get("concurrency", 4) < 1:
            raise ValueError("ASR concurrency must be positive")

    async def transcribe(self, chunk):
        async with self.slots:
            result = await self.http.post(
                "/chat/completions",
                {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio_url", "audio_url": {"url": chunk.audio}}
                            ],
                        }
                    ],
                    "temperature": 0,
                    "max_tokens": self.config.get("max_tokens", 512),
                    "stream": False,
                },
            )
        choice = result["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("ASR output was truncated")
        text = choice["message"]["content"]
        if not isinstance(text, str):
            raise TypeError("ASR response must contain text (empty is valid silence)")
        # Qwen's chat API may include its native language header.
        match = re.fullmatch(r"\s*language\s+(.+?)<asr_text>(.*)", text, re.DOTALL)
        language, text = match.groups() if match else (None, text)
        return {"text": text.strip(), "language": language, "model": self.model}

    async def close(self):
        await self.http.close()


class TranscriptionStream:
    """Per-session FIFO inference, independent of the session's decision lock.

    Every prefix revision is retained for as-of queries. A later correction must
    never replace the text available to an earlier frozen event.
    """

    def __init__(self, client, trace, on_update):
        self.client, self.trace, self.on_update = client, trace, on_update
        cfg = client.config
        self.segment_seconds = float(cfg.get("segment_seconds", 10))
        self.max_queue = int(cfg.get("max_queue", 32))
        self.attempts = int(cfg.get("max_attempts", 2))
        self.timeout = float(cfg.get("timeout", 30))
        if (
            not math.isfinite(self.segment_seconds)
            or not 0 < self.segment_seconds <= 30
        ):
            raise ValueError("ASR segment_seconds must be in (0, 30]")
        if min(self.max_queue, self.attempts, self.timeout) <= 0:
            raise ValueError("Invalid ASR queue, attempts, or timeout")
        self.entries, self.revisions, self.identities = [], [], {}
        self.queue = deque()
        self.runner = None
        self.closed = False
        self.changed = asyncio.Event()
        self.segment = 0
        self.start = self.end = None
        self.pcm = b""
        self.source_ids = []

    def submit(self, chunk):
        if self.closed:
            raise ValueError("ASR input is closed")
        identity = (chunk.start_time, chunk.end_time, chunk.sha256)
        if chunk.id in self.identities:
            if identity != self.identities[chunk.id]:
                raise ValueError("ASR audio ID reused with different content/time")
            return
        if chunk.end_time - chunk.start_time > self.segment_seconds + 1e-8:
            raise ValueError(
                "Split ASR input into chunks no longer than segment_seconds"
            )
        if self.entries and chunk.start_time < self.entries[-1]["end_time"] - 1e-8:
            raise ValueError("ASR audio chunks overlap or move backward")
        if (
            sum(e["status"] in {"queued", "running"} for e in self.entries)
            >= self.max_queue
        ):
            raise ValueError(
                "ASR input queue is full; retry this chunk, do not drop it"
            )
        entry = {
            "audio_id": chunk.id,
            "start_time": chunk.start_time,
            "end_time": chunk.end_time,
            "status": "queued",
        }
        self.identities[chunk.id] = identity
        self.entries.append(entry)
        self.queue.append((entry, chunk))
        self.trace.emit(
            "asr_audio_received", audio=chunk.to_dict(), role="input_preprocessing"
        )
        if self.runner is None or self.runner.done():
            self.runner = asyncio.create_task(
                self._run(), name=f"{self.trace.session_id}:asr-input"
            )

    def evidence(self, cutoff):
        latest = {}
        for row in self.revisions:
            if row["end_time"] <= cutoff:
                latest[row["segment_id"]] = row
        return copy.deepcopy(list(latest.values()))

    def source_unavailable(self, *, audio_id, start_time, end_time, error, **source):
        """Expose a failed input interval without fabricating silent audio."""
        if self.closed or not all(math.isfinite(t) for t in (start_time, end_time)) or not 0 <= start_time < end_time:
            raise ValueError('Invalid unavailable audio interval')
        if any(e['audio_id'] == audio_id for e in self.entries):
            return
        entry = {'audio_id': audio_id, 'start_time': start_time, 'end_time': end_time,
                 'status': 'failed', 'error': error, **source}
        self.entries.append(entry)
        self.trace.emit('asr_source_error', **entry)
        self._notify()

    def status(self, cutoff):
        relevant = [e for e in self.entries if e["end_time"] <= cutoff]
        evidence = self.evidence(cutoff)
        failed = [
            e
            for e in relevant
            if e["status"] in {"failed", "cancelled"}
            and not any(
                r["start_time"] <= e["start_time"] and r["end_time"] >= e["end_time"]
                for r in evidence
            )
        ]
        return {
            "mode": "continuous_transcription",
            "model": self.client.model,
            "pending": [
                copy.deepcopy(e)
                for e in relevant
                if e["status"] in {"queued", "running"}
            ],
            "failed": copy.deepcopy(failed[-8:]),
            "failed_count": len(failed),
            "received_through": max((e["end_time"] for e in relevant), default=None),
            "transcribed_through": max((r["end_time"] for r in evidence), default=None),
            "timestamp_resolution": "audio_window_not_word_alignment",
            "speech_only": True,
        }

    def _notify(self):
        self.changed.set()
        self.changed = asyncio.Event()
        self.on_update()

    def _seal(self):
        if (
            self.revisions
            and self.revisions[-1]["segment_id"] == f"asr-{self.segment}"
            and not self.revisions[-1]["is_final"]
        ):
            # Closing a window changes no text and uses no later audio.
            row = {**self.revisions[-1], "is_final": True}
            self.revisions.append(row)
            self.trace.emit("transcript_segment_closed", **row)

    async def _run(self):
        while self.queue:
            entry, chunk = self.queue.popleft()
            if (
                self.start is None
                or abs(chunk.start_time - self.end) > 1 / 16000 + 1e-8
                or chunk.end_time - self.start > self.segment_seconds + 1e-8
            ):
                self._seal()
                self.segment += 1
                self.start, self.pcm, self.source_ids = chunk.start_time, b"", []
            self.pcm += pcm_bytes(chunk)
            self.end = chunk.end_time
            self.source_ids.append(chunk.id)
            prefix = AudioChunk(
                f"asr-{self.segment}-r{len(self.source_ids)}",
                self.start,
                self.end,
                wav_url(self.pcm),
            )
            entry["status"] = "running"
            try:
                for attempt in range(1, self.attempts + 1):
                    entry["attempt"] = attempt
                    self.trace.emit(
                        "asr_request",
                        audio_id=chunk.id,
                        attempt=attempt,
                        audio=prefix.to_dict(),
                        role="input_preprocessing",
                    )
                    token = WIRE_CONTEXT.set(
                        (
                            self.trace,
                            {
                                "audio_id": chunk.id,
                                "module": "asr_input",
                                "attempt": attempt,
                            },
                        )
                    )
                    started = time.monotonic()
                    try:
                        result = await asyncio.wait_for(
                            self.client.transcribe(prefix), self.timeout
                        )
                        if not isinstance(result, dict) or not isinstance(
                            result.get("text"), str
                        ):
                            raise TypeError(
                                "ASR must return a text field; failure is not silence"
                            )
                        break
                    except Exception as exc:
                        entry["error"] = f"{type(exc).__name__}: {exc}"
                        self.trace.emit(
                            "asr_error",
                            **entry,
                            elapsed_ms=(time.monotonic() - started) * 1000,
                            will_retry=attempt < self.attempts,
                        )
                        if attempt == self.attempts:
                            raise
                    finally:
                        WIRE_CONTEXT.reset(token)
                row = {
                    "segment_id": f"asr-{self.segment}",
                    "revision": len(self.source_ids),
                    "audio_id": chunk.id,
                    "source_audio_ids": list(self.source_ids),
                    "start_time": self.start,
                    "end_time": self.end,
                    "video_time": self.end,
                    "text": result["text"],
                    "language": result.get("language"),
                    "model": self.client.model,
                    "modality": "transcript",
                    "source": "asr",
                    "is_final": self.end - self.start
                    >= self.segment_seconds - 1 / 16000,
                    "timestamp_resolution": "audio_window_not_word_alignment",
                }
                self.revisions.append(row)
                entry["status"] = "completed"
                entry.pop("error", None)
                self.trace.emit(
                    "transcript_received",
                    **row,
                    elapsed_ms=(time.monotonic() - started) * 1000,
                )
            except asyncio.CancelledError:
                entry["status"] = "cancelled"
                self._notify()
                raise
            except Exception:
                entry["status"] = "failed"
            self._notify()

    async def wait_until(self, cutoff):
        while True:
            changed = self.changed
            if not self.status(cutoff)["pending"]:
                return
            await changed.wait()

    async def close(self):
        self.closed = True
        if self.runner and not self.runner.done():
            self.runner.cancel()
            await asyncio.gather(self.runner, return_exceptions=True)
        for entry, _ in self.queue:
            entry["status"] = "cancelled"
        self.queue.clear()
        self.pcm = b""
        self.changed.set()

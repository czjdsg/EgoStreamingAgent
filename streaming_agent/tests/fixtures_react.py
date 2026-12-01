"""Shared fixtures retained without superseded-protocol test classes."""
from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import PROTOCOL_VERSION, strict_loads, validate
from streaming_agent.foreground import ForegroundClient
from streaming_agent.profile_memory import ProfileMemory
from streaming_agent.runtime import OnlineInbox, Session
from streaming_agent.transcription import wav_url
from streaming_agent.types import AudioChunk, Frame
from .read_observations import read_context

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="


def frame(t):
    return Frame(f"f{t}", float(t), PNG)


class SpeechIntent(dict):
    """Fixture convenience for explicitly declared reply scope/completion."""

    def __init__(self, text, tids=None, complete=None):
        super().__init__(text=text, focus=list(dict.fromkeys([*(tids or []), *(complete or [])])))
        self.targets, self.finish = tids or [], complete or []


def output(**changes):
    speech = changes.pop("speech", "")
    explicit_focus = changes.pop("focus", None)
    tasks = list(changes.pop("tasks", []))
    tasks += [
        {"op": "terminate", "task_id": tid} for tid in getattr(speech, "finish", [])
    ]
    if isinstance(speech, str):
        speech = {"text": speech, "focus": list(explicit_focus or [])}
    elif isinstance(speech, dict):
        speech = copy.deepcopy(speech)
        if explicit_focus is not None:
            speech['focus'] = list(explicit_focus)
    return {
        "speech": speech,
        "tasks": tasks,
        "tools": [],
        "preferences": [],
        **changes,
    }


def add(tid="T1", text="Question", mode="question", source="u1", quote="Question"):
    return {"op": "add", "task_id": tid, "text": text, "mode": mode}


def say(text="Answer", tids=None, complete=None):
    return SpeechIntent(text, tids, complete)


def call(name="delegate", task="T1", args=None, deps=None):
    arguments = copy.deepcopy(
        args if args is not None else {"instruction": "Investigate"}
    )
    if name == "delegate" and task not in {None, "T1"}:
        arguments["task_id"] = task
    result = {"name": name, "arguments": arguments}
    if deps is not None:
        result["depends_on"] = deps  # Explicit legacy fields are rejected in v8 tests.
    return result


def latest_data(messages):
    return read_context(messages)


class Model:
    def __init__(self, callback=None, *, memory_callback=None):
        self.callback = callback or (lambda data, n: output())
        self.memory_callback = memory_callback
        self.calls, self.compacts, self.memory_calls = [], [], []

    async def act(self, messages):
        self.calls.append(copy.deepcopy(messages))
        result = self.callback(latest_data(messages), len(self.calls))
        if asyncio.iscoroutine(result):
            result = await result
        return result

    async def memorize(self, messages):
        self.memory_calls.append(copy.deepcopy(messages))
        data = latest_data(messages)
        callback = self.memory_callback or self.callback
        result = callback(data, len(self.memory_calls) if self.memory_callback else len(self.calls))
        if asyncio.iscoroutine(result):
            result = await result
        if self.memory_callback:
            return result
        # Existing scripted callbacks share visual-record fixtures; the two
        # model roles still return separate action and record envelopes.
        records = result.get('records') if isinstance(result, dict) else None
        if records is None:
            state = data.get('recorded_activity') or {}
            records = [] if state.get('active_id') or state.get('activity') else [
                {'id': 'activity_1', 'place': None, 'activity': 'I observe the current scene'}]
        return {'records': records}

    async def compact(self, messages):
        self.compacts.append(copy.deepcopy(messages))
        return {
            "summary": "SCRIPTED checkpoint: preserve user goals and old visual evidence references.",
            "continuation": {
                name: []
                for name in (
                    "goals_and_constraints",
                    "progress_and_decisions",
                    "next_steps",
                    "open_questions",
                    "evidence_and_uncertainty",
                )
            },
        }


class Workers:
    transcriber = None

    def __init__(self):
        self.calls, self.gates, self.failures = [], {}, set()

    async def run(self, kind, payload):
        self.calls.append((kind, copy.deepcopy(payload)))
        if kind in self.gates:
            await self.gates[kind].wait()
        if kind in self.failures:
            raise RuntimeError("SCRIPTED service failure")
        if kind == "memory_retrieve":
            return {"frames": [frame(0).to_dict()]}
        if kind == "keyframe_write":
            return {"stored": payload["arguments"]["frame_id"]}
        return {"text": "SCRIPTED tool result"}


async def until(predicate):
    for _ in range(1500):
        if predicate():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("Timed out waiting for test synchronization")






if __name__ == "__main__":
    unittest.main()

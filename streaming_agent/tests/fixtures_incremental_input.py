"""Shared fixtures retained without superseded-protocol test classes."""
"""Inspect actual messages: no materialized-view adapter in these assertions."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.transcription import wav_url
from streaming_agent.types import AudioChunk
from .fixtures_react import Model, Workers, add, call, frame, output, say, until


def observation(messages):
    for message in reversed(messages):
        if message["role"] == "user" and isinstance(message["content"], list):
            value = json.loads(message["content"][0]["text"])
            if "time" in value:
                return value
    raise AssertionError("No observation")



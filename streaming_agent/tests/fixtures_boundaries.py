"""Shared fixtures retained without superseded-protocol test classes."""
import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from aiohttp.test_utils import TestClient, TestServer

from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.gateway import create_app
from streaming_agent.runtime import OnlineInbox, Session
from streaming_agent.transcription import TranscriptionStream, wav_url
from streaming_agent.trace import Trace
from streaming_agent.types import AudioChunk
from streaming_agent.workers import Workers as RealWorkers
from .fixtures_react import (
    Model,
    Workers,
    add,
    call,
    frame,
    latest_data,
    output,
    say,
    until,
)



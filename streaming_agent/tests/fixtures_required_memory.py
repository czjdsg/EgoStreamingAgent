"""Shared fixtures retained without superseded-protocol test classes."""
"""Every accepted camera batch has model-authored memory, committed before indexing."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, output, until
from .fixtures_egocentric_memory import scene
from streaming_agent.types import Frame


def initial(**changes):
    # Existing fixtures intentionally use the same frame as onset and evidence.
    if "frame_id" in changes:
        changes.setdefault("start_frame_id", changes["frame_id"])
    return {
        "activity": "Cooking",
        "phase": "Preparation",
        "action": "Wash cup",
        "note": "SCRIPTED hands washing a cup",
        **changes,
    }


def camera(t):
    return Frame(**scene(t))


def observation(messages):
    return json.loads(messages[-1]["content"][0]["text"])





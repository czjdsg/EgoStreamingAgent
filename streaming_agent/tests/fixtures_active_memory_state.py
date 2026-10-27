"""Shared fixtures retained without superseded-protocol test classes."""
"""Committed writing state, timeline ownership and real observation messages."""

import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.hierarchical_memory import HierarchicalMemory
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, frame, output


def observation(messages):
    return json.loads(messages[-1]["content"][0]["text"])





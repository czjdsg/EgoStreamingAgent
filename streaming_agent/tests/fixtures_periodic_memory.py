"""Shared fixtures retained without superseded-protocol test classes."""
"""Cadence, temporal coverage, interruptions, rotation and actual wire prefixes."""

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, output, add, say
from .fixtures_required_memory import camera, initial, observation



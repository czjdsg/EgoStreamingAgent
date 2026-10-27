"""Shared fixtures retained without superseded-protocol test classes."""
"""A successful memory review covers every seen frame; gaps never become state."""

import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, output, add, say
from .fixtures_required_memory import camera, initial



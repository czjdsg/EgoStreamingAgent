"""Shared fixtures retained without superseded-protocol test classes."""
"""Archive publication, as-of text/vector isolation, and live frame access."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, output, add, say
from .fixtures_required_memory import camera, initial, observation




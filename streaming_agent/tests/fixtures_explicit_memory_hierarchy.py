"""Shared fixtures retained without superseded-protocol test classes."""
"""Incomplete model hierarchies cannot be accepted by silently inheriting state."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, model_contract, validate
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, output
from .fixtures_required_memory import initial, camera



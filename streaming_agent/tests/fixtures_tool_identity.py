"""Shared fixtures retained without superseded-protocol test classes."""
"""Tool IDs come from accepted harness transactions, not model-generated JSON."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import OUTPUT_SCHEMA, model_contract, validate
from streaming_agent.runtime import Session
from .fixtures_incremental_input import observation
from .fixtures_react import Model, Workers, add, call, frame, output, until




if __name__ == "__main__":
    unittest.main()

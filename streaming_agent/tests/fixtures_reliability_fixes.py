"""Shared fixtures retained without superseded-protocol test classes."""
"""Regression coverage for the actual full-run failures, including execution state."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, strict_loads, validate
from streaming_agent.foreground import (
    AgentOutput,
    ForegroundClient,
    observation_message,
)
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers as RealWorkers
from .fixtures_compaction_unlimited import checkpoint
from .fixtures_incremental_input import observation
from .fixtures_react import Model, Workers, add, call, frame, output, say, until







"""Shared fixtures retained without superseded-protocol test classes."""
"""Exercise lost retrieval provenance, missing handoffs and unfinished execution."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.foreground import ForegroundClient
from streaming_agent.memory import EvidenceStore
from streaming_agent.replay import settle as settle_replay
from streaming_agent.runtime import HarnessError, Session
from streaming_agent.wearable import run_case, settle
from .fixtures_compaction_unlimited import CompactModel, checkpoint, long_checkpoint
from .fixtures_incremental_input import observation
from .fixtures_react import Model, Workers, add, call, frame, output, say
from .test_wearable import cache_steps, cache_metadata





"""Shared fixtures retained without superseded-protocol test classes."""
"""Rejected JSON/actions are observable skips, never fabricated successful turns."""

import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import HarnessError, Session
from streaming_agent.wearable import settle
from streaming_agent.workers import Workers
from streaming_agent.wearable import run_case as run_wearable
from streaming_agent.egolife import make_plan, run_case as run_egolife
from streaming_agent.types import Frame
from .fixtures_react import Model, Workers as FakeWorkers, add, call, output, say
from .fixtures_required_memory import camera, initial
from .test_wearable import cache_steps, cache_metadata




if __name__ == '__main__':
    unittest.main()

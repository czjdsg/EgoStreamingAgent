"""Shared fixtures retained without superseded-protocol test classes."""
"""Regression paths from the local 27B failures; no model/service calls."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import tool_argument_issues, validate
from streaming_agent.protocol_errors import repair_feedback
from streaming_agent.runtime import Session
from streaming_agent.task_contract import TASK_PROMPT
from .fixtures_react import Model, Workers, add, call, frame, output, say, until


def feedback(model):
    return json.loads(model.calls[-1][-1]["content"][0]["text"])





"""Shared fixtures retained without superseded-protocol test classes."""
"""Real failure shapes, local tool recovery, and unchanged execution guards."""

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, validate
from streaming_agent.foreground import ForegroundClient
from streaming_agent.memory import EvidenceStore
from streaming_agent.runtime import Session
from streaming_agent.wearable import run_case
from .fixtures_react import Model, Workers, add, call, frame, output, say
from .test_wearable import cache_steps, cache_metadata


def malformed_write():
    return call(
        "keyframe_write",
        None,
        {
            "frame_id": "f0",
            "event": {
                "object": {
                    "description": "cup",
                    "frame_id": "f0",
                    "view": {"bbox_1000": [0, 0, 1000, 1000]},
                }
            },
        },
    )


def corrected_write(task=None):
    return call(
        "keyframe_write",
        task,
        {
            "frame_id": "f0",
            "event": {
                "text": "A cup is visible.",
                "object": {
                    "description": "cup",
                    "view": {"frame_id": "f0", "bbox_1000": [0, 0, 1000, 1000]},
                },
            },
        },
    )





"""Shared fixtures retained without superseded-protocol test classes."""
"""Tree identity, temporal containment, ROI indexing, handoff and optional real time."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import model_contract, validate
from streaming_agent.hierarchical_memory import HierarchicalMemory
from streaming_agent.real_time import CaptureClock, epoch, wall_window
from streaming_agent.runtime import Session
from streaming_agent.types import Frame
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, add, output, frame







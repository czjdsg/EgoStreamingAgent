"""Shared fixtures retained without superseded-protocol test classes."""
import argparse
import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig, estimate_tokens
from streaming_agent.runtime import OnlineInbox, Session
from streaming_agent.settings import add_input_buffer_argument, resolve_settings
from streaming_agent.workers import Workers as RealWorkers
from .fixtures_react import (
    Model,
    Workers,
    add,
    call,
    frame,
    latest_data,
    output,
    say,
    until,
)


def image_ids(messages):
    return [
        block["frame_id"]
        for message in messages
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "image_url"
    ]



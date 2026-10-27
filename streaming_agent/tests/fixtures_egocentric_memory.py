"""Shared fixtures retained without superseded-protocol test classes."""
"""Behavioral checks for ROI indexing, causal updates and ReAct integration."""

import asyncio
import base64
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import httpx
from PIL import Image

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import validate
from streaming_agent.memory import EvidenceStore
from streaming_agent.memory_images import crop_frame
from streaming_agent.runtime import Session
from streaming_agent.types import Frame
from streaming_agent.workers import Workers as RealWorkers
from .fixtures_react import Model, add, call, output, say


def scene(t, color="red", background="green", ident=None):
    image = Image.new("RGB", (100, 80), background)
    image.paste(Image.new("RGB", (50, 80), color), (0, 0))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return {
        "id": ident or f"f{t}",
        "video_time": float(t),
        "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
    }


def event_args(frame, text="A red cup is visible", **event):
    return {"frame_id": frame["id"], "event": {"text": text, **event}}


def boxed(frame, name="red cup"):
    return {
        "description": name,
        "view": {"frame_id": frame["id"], "bbox_1000": [0, 0, 500, 1000]},
    }





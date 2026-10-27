"""Shared fixtures retained without superseded-protocol test classes."""
"""Real context windows, committed activity catalogs and read identity; no model calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_react import Model, frame


def observation(messages):
    for message in reversed(messages):
        if message['role']=='user' and isinstance(message['content'],list):
            value=json.loads(message['content'][0]['text'])
            if 'time' in value:return value
    raise AssertionError('No current observation')


class ObservationModel(Model):
    """Read the actual sparse input, rather than the older fixture's materialized view."""
    async def act(self,messages):
        self.calls.append(copy.deepcopy(messages))
        return self.callback(observation(messages),len(self.calls))



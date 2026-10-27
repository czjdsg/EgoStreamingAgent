"""Shared fixtures retained without superseded-protocol test classes."""
"""Long handoffs remain intact; structure, task continuity and cancellation still apply."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, validate
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from .fixtures_react import Model, Workers, add, frame, latest_data, output


def checkpoint(summary="The cup was last seen at f1, 1s. Continue watching for it."):
    return {
        "summary": summary,
        "continuation": {
            key: []
            for key in (
                "goals_and_constraints",
                "progress_and_decisions",
                "next_steps",
                "open_questions",
                "evidence_and_uncertainty",
            )
        },
    }


def long_checkpoint():
    result = checkpoint("Observed details. " * 4000 + "ESSENTIAL_TAIL at f1, 1s.")
    result["continuation"]["next_steps"] = [f"Pending step {i}" for i in range(40)] + [
        "LAST_PENDING_STEP"
    ]
    result["continuation"]["evidence_and_uncertainty"] = [
        "x" * 12000 + "UNCERTAIN_TAIL"
    ]
    return result


class CompactModel(Model):
    def __init__(self, results, callback=None):
        super().__init__(
            callback
            or (
                lambda d, n: output(
                    tasks=[add(mode="watch_until_cancel")] if n == 1 else []
                )
            )
        )
        self.results = results

    async def compact(self, messages):
        self.compacts.append(copy.deepcopy(messages))
        result = self.results[min(len(self.compacts) - 1, len(self.results) - 1)]
        return copy.deepcopy(result)




if __name__ == "__main__":
    unittest.main()

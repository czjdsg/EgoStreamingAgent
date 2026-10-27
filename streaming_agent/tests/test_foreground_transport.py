"""Retry transient inference failures without changing the request or committing actions."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from streaming_agent.foreground import ForegroundClient, observation_message
from .fixtures_react import output


class ForegroundTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_failures_repeat_identical_body_and_return_once(self):
        for initial in (429, 504, "transport", "image_timeout"):
            with self.subTest(initial=initial):
                client = ForegroundClient({"model": "test", "base_url": "https://model.invalid/v1", "transport_attempts": 3})
                await client.chat.http.client.aclose()
                bodies = []

                def respond(request):
                    bodies.append(request.content)
                    if len(bodies) == 1:
                        if initial == "transport":
                            raise httpx.ReadTimeout("test timeout", request=request)
                        if initial == "image_timeout":
                            return httpx.Response(400, json={"error": "Download multimodal file timed out"})
                        return httpx.Response(initial, json={"error": "temporary service failure"})
                    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(output())}, "finish_reason": "stop"}]})

                client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                try:
                    with patch("streaming_agent.foreground.asyncio.sleep", new_callable=AsyncMock):
                        result = await client.act([observation_message({"time": 1})])
                    self.assertEqual(result, output())
                    self.assertEqual(len(bodies), 2)
                    self.assertEqual(bodies[0], bodies[1])
                finally:
                    await client.close()

    async def test_permanent_error_and_cancellation_are_not_retried(self):
        for failure in (400, 401, "cancel"):
            with self.subTest(failure=failure):
                client = ForegroundClient({"model": "test", "base_url": "https://model.invalid/v1", "transport_attempts": 3})
                await client.chat.http.client.aclose()
                calls = []

                def respond(request):
                    calls.append(request)
                    if failure == "cancel":
                        raise asyncio.CancelledError()
                    return httpx.Response(failure, json={"error": "invalid request"})

                client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
                try:
                    expected = asyncio.CancelledError if failure == "cancel" else httpx.HTTPStatusError
                    with self.assertRaises(expected):
                        await client.act([observation_message({"time": 1})])
                    self.assertEqual(len(calls), 1)
                finally:
                    await client.close()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from streaming_agent.clients import ChatClient
from streaming_agent.images import ImageTransport
from streaming_agent.trace import Trace, WIRE_CONTEXT
from .fixtures_react import PNG, frame


class ImageTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_remote_url_matches_image_and_preserves_local_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "url").write_text("https://images.example/secret-prefix/jev\n")
            (root / "key").write_text("private-api-key\n")
            client = ChatClient(
                {
                    "base_url": "https://model.example/v1",
                    "model": "remote",
                    "api_key_file": str(root / "key"),
                    "image_transport": "url",
                    "image_publish_dir": str(root / "images"),
                    "image_url_base_file": str(root / "url"),
                }
            )
            seen = []

            def respond(request):
                self.assertEqual(
                    request.headers["Authorization"], "Bearer private-api-key"
                )
                seen.append(json.loads(request.content))
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": "Visible"}}]}
                )

            await client.http.client.aclose()
            client.http.client = httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            )
            trace = Trace(root / "trace", "test")
            context = WIRE_CONTEXT.set((trace, {"module": "answer"}))
            original = frame(0).to_dict()
            try:
                self.assertEqual(
                    await client.generate("Inspect", {}, [original, original]),
                    "Visible",
                )
            finally:
                WIRE_CONTEXT.reset(context)
                await client.close()
            raw = base64.b64decode(PNG.split(",", 1)[1])
            digest = hashlib.sha256(raw).hexdigest()
            images = [
                part["image_url"]["url"]
                for part in seen[0]["messages"][1]["content"]
                if part["type"] == "image_url"
            ]
            self.assertEqual(
                images,
                [f"https://images.example/secret-prefix/jev/{digest[:2]}/{digest}.png"]
                * 2,
            )
            self.assertEqual(
                (root / "images" / digest[:2] / f"{digest}.png").read_bytes(), raw
            )
            self.assertEqual(original["image"], PNG)
            self.assertEqual(ImageTransport({}).prepare(original), PNG)
            logged = trace.path.read_text()
            self.assertNotIn("secret-prefix", logged)
            self.assertNotIn("private-api-key", logged)
            self.assertIn("[IMAGE_POOL]", logged)
            self.assertEqual((root / "trace" / "assets" / digest).read_bytes(), raw)

    async def test_local_chat_keeps_base64_without_publishing(self):
        client = ChatClient({"base_url": "http://127.0.0.1:8066/v1", "model": "local"})

        def respond(request):
            body = json.loads(request.content)
            self.assertEqual(
                body["messages"][1]["content"][-1]["image_url"]["url"], PNG
            )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "OK"}}]}
            )

        await client.http.client.aclose()
        client.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            self.assertEqual(
                await client.generate("Inspect", {}, [frame(0).to_dict()]), "OK"
            )
        finally:
            await client.close()

    async def test_publishing_error_does_not_fall_back_to_base64(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "url").write_text("https://images.example/private")
            client = ChatClient(
                {
                    "base_url": "https://model.example/v1",
                    "model": "remote",
                    "image_transport": "url",
                    "image_publish_dir": str(root / "pool"),
                    "image_url_base_file": str(root / "url"),
                }
            )
            await client.http.client.aclose()

            def unexpected(request):
                self.fail("A failed publication must not send a model request")

            client.http.client = httpx.AsyncClient(
                transport=httpx.MockTransport(unexpected)
            )
            try:
                with self.assertRaises(ValueError):
                    await client.generate(
                        "Inspect",
                        {},
                        [{**frame(0).to_dict(), "image": "data:image/png;base64,"}],
                    )
            finally:
                await client.close()

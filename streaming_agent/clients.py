from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx

from .images import ImageTransport
from .trace import wire


class JSONClient:
    def __init__(
        self,
        base_url,
        *,
        api_key_env=None,
        api_key_file=None,
        timeout=300,
        trace_replacements=None,
        transport_attempts=1,
    ):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.username
            or parsed.password
            or parsed.query
        ):
            raise ValueError(
                "Use an HTTP(S) endpoint without embedded credentials or query parameters"
            )
        self.base_url = base_url.rstrip("/")
        if api_key_env and api_key_file:
            raise ValueError("Choose api_key_env or api_key_file")
        self.api_key_env = api_key_env
        self.api_key_file = Path(api_key_file).expanduser() if api_key_file else None
        self.trace_replacements = trace_replacements or {}
        if type(transport_attempts) is not int or transport_attempts < 1:
            raise ValueError("transport_attempts must be a positive integer")
        self.transport_attempts = transport_attempts
        self.client = httpx.AsyncClient(timeout=timeout, trust_env=False)

    def _trace_value(self, value):
        if isinstance(value, dict):
            return {k: self._trace_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._trace_value(v) for v in value]
        if isinstance(value, str):
            for secret, replacement in self.trace_replacements.items():
                value = value.replace(secret, replacement)
        return value

    async def post(self, path, body):
        # Opt-in retries for idempotent inference requests. Side-effectful
        # background endpoints keep the default single attempt.
        for attempt in range(self.transport_attempts):
            try:
                return await self._post_once(path, body)
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                if (status is not None and status not in {429, 500, 502, 503, 504}) or attempt + 1 == self.transport_attempts:
                    raise
                delay = min(2 ** (attempt + 1), 30)
                wire("http_transport_retry", attempt=attempt + 1,
                     status_code=status, error_type=type(exc).__name__, delay_seconds=delay)
                await asyncio.sleep(delay)

    async def _post_once(self, path, body):
        headers = {"Content-Type": "application/json"}
        if self.api_key_env or self.api_key_file:
            key = (
                self.api_key_file.read_text().strip()
                if self.api_key_file
                else os.environ.get(self.api_key_env)
            )
            if not key:
                raise ValueError("Missing model API credential")
            headers["Authorization"] = f"Bearer {key}"
        url = self.base_url + path
        wire("http_request", url=url, request=self._trace_value(body))
        started = time.monotonic()
        try:
            response = await self.client.post(url, json=body, headers=headers)
            try:
                data = response.json()
            except ValueError:
                data = {"non_json_body": response.text}
            wire(
                "http_response",
                url=url,
                status_code=response.status_code,
                response=self._trace_value(data),
                elapsed_ms=(time.monotonic() - started) * 1000,
            )
            response.raise_for_status()
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            return data
        except Exception as exc:
            wire(
                "http_error",
                url=url,
                error=self._trace_value(f"{type(exc).__name__}: {exc}"),
            )
            raise

    async def close(self):
        await self.client.aclose()


class ChatClient:
    def __init__(self, config):
        self.model = config["model"]
        self.images = ImageTransport(config)
        self.http = JSONClient(
            config["base_url"],
            api_key_env=config.get("api_key_env"),
            api_key_file=config.get("api_key_file"),
            timeout=config.get("timeout", 300),
            trace_replacements=self.images.trace_replacements,
        )

    async def generate(
        self,
        system,
        data,
        frames=(),
        *,
        structured=False,
        max_tokens=1500,
        schema=None,
        json_mode=False,
    ):
        contents = [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]
        for frame in frames:
            contents.extend(
                [
                    {
                        "type": "text",
                        "text": f"Frame {frame['id']}, video time {frame['video_time']} s",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": self.images.prepare(frame)},
                    },
                ]
            )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": contents},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "worker_output",
                    "strict": True,
                    "schema": schema,
                },
            }
        elif structured or json_mode:
            body["response_format"] = {"type": "json_object"}
        response = await self.http.post("/chat/completions", body)
        if response["choices"][0].get("finish_reason") == "length":
            raise ValueError("Model output was truncated")
        content = response["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Model returned empty/non-text content")
        return json.loads(content) if structured else content.strip()

    async def close(self):
        await self.http.close()

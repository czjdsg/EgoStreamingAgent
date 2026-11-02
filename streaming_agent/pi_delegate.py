"""Run the official Pi SDK as an isolated asynchronous delegate process."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
from urllib.parse import urlsplit

from .images import ImageTransport
from .trace import wire

SDK_VERSION = "1.5.0"
BRIDGE = Path(__file__).with_name("pi_backend") / "bridge.mjs"


class PiDelegate:
    def __init__(self, config, directory):
        self.config = dict(config)
        self.directory = Path(directory) / "delegates"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.base_url = config["base_url"].rstrip("/")
        endpoint = urlsplit(self.base_url)
        if endpoint.scheme not in {"http", "https"} or not endpoint.netloc or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("Pi base_url must be an HTTP(S) model API base URL without embedded credentials")
        self.model = config.get("model")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Pi background.model is required")
        if config.get("backend", "pi") != "pi":
            raise ValueError("background.backend must be pi; base_url now selects an OpenAI-compatible model endpoint")
        self.node = shutil.which(config.get("node_binary", "node"))
        if not self.node:
            raise ValueError("Pi requires Node.js >=22.19; configure background.node_binary")
        self.package_dir = Path(config.get("pi_package_dir", BRIDGE.parent)).expanduser().resolve()
        package = self.package_dir / "node_modules/@earendil-works/pi-coding-agent/package.json"
        if not package.is_file():
            raise ValueError(f"Pi SDK is not installed in {self.package_dir}; install the pinned pi_backend/package.json there")
        version = json.loads(package.read_text())["version"]
        if version != SDK_VERSION:
            raise ValueError(f"Pi SDK version must match the integration lockfile ({SDK_VERSION}); found {version}")
        self.timeout = config.get("timeout", 2400)
        if not isinstance(self.timeout, (int, float)) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Pi timeout must be positive")
        if sum(bool(config.get(key)) for key in ("api_key", "api_key_env", "api_key_file")) > 1:
            raise ValueError("Choose one of api_key, api_key_env, api_key_file")
        self.images = ImageTransport(config)
        self.processes = set()
        self.closed = False

    def _api_key(self):
        if self.config.get("api_key_file"):
            value = Path(self.config["api_key_file"]).expanduser().read_text().strip()
        elif self.config.get("api_key_env"):
            value = os.environ.get(self.config["api_key_env"], "")
        else:
            value = self.config.get("api_key", "")
        if not value and (self.config.get("api_key_file") or self.config.get("api_key_env")):
            raise ValueError("Missing configured Pi model API credential")
        return value

    def _redact(self, value, key):
        replacements = dict(self.images.trace_replacements)
        if key:
            replacements[key] = "[MODEL_API_KEY]"
        if isinstance(value, dict):
            return {k: self._redact(v, key) for k, v in value.items()}
        if isinstance(value, list):
            return [self._redact(v, key) for v in value]
        if isinstance(value, str):
            for secret, replacement in replacements.items():
                value = value.replace(secret, replacement)
        return value

    @staticmethod
    async def _terminate(process):
        # Bash/tools inherit the child's process group. Stop the entire job on
        # timeout/cancellation, rather than leaving a detached delegate behind.
        if process.returncode is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), 3)
        except asyncio.TimeoutError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()

    async def solve(self, payload):
        if self.closed:
            raise RuntimeError("Pi delegate has been closed")
        key = self._api_key()
        identity = json.dumps([payload["session_id"], payload["meta"]["logical_id"]], ensure_ascii=False)
        folder = self.directory / hashlib.sha256(identity.encode()).hexdigest()[:24]
        folder.mkdir(exist_ok=False)
        work = folder / "work"
        evidence = work / "evidence"
        evidence.mkdir(parents=True)
        selected = {}
        for result in payload.get("results", []):
            for frame in result.get("frames", []):
                if "image" in frame:
                    selected[frame["id"]] = frame
        selected.update({frame["id"]: frame for frame in payload["frames"]})
        frames = []
        for frame in sorted(selected.values(), key=lambda f: f["video_time"]):
            if frame["video_time"] > payload["video_time"]:
                raise ValueError("Delegated evidence exceeds the available video cutoff")
            match = re.fullmatch(r"data:(image/(?:jpeg|jpg|png|webp|gif));base64,(.*)", frame["image"], re.DOTALL)
            if not match:
                raise ValueError("Pi frame evidence must be an archived image data URL")
            raw = base64.b64decode(match[2], validate=True)
            digest = hashlib.sha256(raw).hexdigest()
            suffix = {"image/jpeg": "jpg", "image/jpg": "jpg"}.get(match[1], match[1].split("/")[1])
            image = evidence / f"{digest}.{suffix}"
            image.write_bytes(raw)
            frames.append({"id": frame["id"], "video_time": frame["video_time"],
                "file": str(image.relative_to(work)), "mime_type": match[1], "sha256": digest})
        task = payload.get("task")
        task_context = {k: task[k] for k in ("id", "text", "mode", "options", "work_notes") if k in task} if task else None
        context = {"instruction": payload["arguments"]["instruction"], "task": task_context,
            "context_checkpoint": payload.get("context_checkpoint"), "video_cutoff": payload["video_time"],
            "tool_results": self._redact(payload.get("results", []), key),
            "audio_evidence": payload.get("audio_evidence", []), "audio_input": payload.get("audio_input", {}),
            "frames": frames}
        # Images already have exact-byte files; avoid duplicating base64 in text evidence.
        def references(value):
            if isinstance(value, dict):
                return {k: references(v) for k, v in value.items()
                        if not (k == "image" and isinstance(v, str) and v.startswith("data:image/"))}
            if isinstance(value, list):
                return [references(v) for v in value]
            return value
        context = references(context)
        (evidence / "context.json").write_text(json.dumps(self._redact(context, key), ensure_ascii=False, indent=2) + "\n")
        model_config = {k: self.config[k] for k in (
            "base_url", "model", "context_window", "max_tokens", "temperature", "thinking_level",
            "reasoning", "input", "tools", "compat", "sampling_params", "retry", "compaction",
        ) if k in self.config}
        transport = {"mode": self.images.mode}
        if self.images.mode == "url":
            transport.update(directory=str(self.images.directory.resolve()), base=self.images.base)
        request = {"work_dir": str(work), "artifact_dir": str(folder), "package_dir": str(self.package_dir),
            "model_config": model_config, "api_key": key, "context": context, "image_transport": transport}
        wire("pi_delegate_started", model=self.model, base_url=self.base_url, sdk_version=SDK_VERSION,
             artifact_dir=str(folder), frame_count=len(frames), bridge_sha256=hashlib.sha256(BRIDGE.read_bytes()).hexdigest())
        env = dict(os.environ)
        if self.config.get("api_key_env"):
            env.pop(self.config["api_key_env"], None)
        env["PI_OFFLINE"] = "1"
        process = await asyncio.create_subprocess_exec(self.node, str(BRIDGE), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=work, env=env,
            start_new_session=True, limit=128 * 1024**2)
        self.processes.add(process)
        final = None
        async def output():
            nonlocal final
            with (folder / "events.jsonl").open("w") as log:
                async for line in process.stdout:
                    event = self._redact(json.loads(line), key)
                    log.write(json.dumps(event, ensure_ascii=False) + "\n")
                    log.flush()
                    if event.get("event") == "result":
                        final = event
                    elif event.get("event") in {"http_request", "http_response"}:
                        fields = {k: v for k, v in event.items() if k != "event"}
                        wire(event["event"], **fields)
                    else:
                        wire("pi_agent_event", record=event)
        reader = asyncio.create_task(output())
        stderr = asyncio.create_task(process.stderr.read())
        try:
            async with asyncio.timeout(self.timeout):
                process.stdin.write(json.dumps(request, ensure_ascii=False).encode())
                await process.stdin.drain()
                process.stdin.close()
                await process.wait()
                await reader
                diagnostic = self._redact((await stderr).decode(errors="replace"), key)
                (folder / "stderr.txt").write_text(diagnostic)
                if process.returncode or not final or final.get("status") != "completed":
                    error = (final or {}).get("error") or diagnostic[-3000:] or f"Pi exited with status {process.returncode}"
                    raise RuntimeError(error)
                text = final.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise RuntimeError("Pi did not return a final text answer")
                result = {"text": text, "backend": {"engine": "pi", "sdk_version": SDK_VERSION,
                    "api": "openai-completions", "model": self.model, "artifact_dir": str(folder),
                    "model_turns": final.get("model_turns"), "tool_calls": final.get("tool_calls")}}
                (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
                return result
        finally:
            await asyncio.shield(self._terminate(process))
            self.processes.discard(process)
            for task in (reader, stderr):
                if not task.done():
                    task.cancel()
            await asyncio.gather(reader, stderr, return_exceptions=True)

    async def close(self):
        self.closed = True
        await asyncio.gather(*(self._terminate(p) for p in list(self.processes)), return_exceptions=True)

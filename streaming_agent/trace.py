"""Append-only traces; image bytes are stored once and referenced by SHA-256."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from collections import deque
from contextvars import ContextVar
from pathlib import Path

WIRE_CONTEXT = ContextVar("streaming_agent_wire_context", default=None)


def wire(event, **data):
    context = WIRE_CONTEXT.get()
    if context:
        trace, identity = context
        trace.emit(event, **identity, **data)


class Trace:
    def __init__(self, directory: str | Path, session_id: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.path = self.directory / "events.jsonl"
        if self.path.exists() and self.path.stat().st_size:
            raise ValueError(
                "Trace directory already contains a session; use a new run directory"
            )
        self._events = deque(maxlen=2048)
        self.sequence = 0
        self._lock = threading.RLock()

    @property
    def events(self):
        return list(self._events)

    def iter_events(self, after=0):
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                if item["seq"] > after:
                    yield item

    def read_events(self, after=0, limit=1000):
        result = []
        for item in self.iter_events(after):
            result.append(item)
            if len(result) >= limit:
                break
        return result

    def externalize(self, obj):
        if isinstance(obj, dict):
            return {
                k: (
                    "[REDACTED]"
                    if k.lower()
                    in {"authorization", "api_key", "token", "access_token"}
                    else self.externalize(v)
                )
                for k, v in obj.items()
            }
        if isinstance(obj, (list, tuple)):
            return [self.externalize(x) for x in obj]
        if (
            isinstance(obj, str)
            and obj.startswith(("data:image/", "data:audio/"))
            and ";base64," in obj
        ):
            raw = base64.b64decode(obj.split(",", 1)[1], validate=True)
            digest = hashlib.sha256(raw).hexdigest()
            folder = self.directory / "assets"
            folder.mkdir(exist_ok=True)
            path = folder / digest
            if not path.exists():
                path.write_bytes(raw)
            return {
                "asset": f"assets/{digest}",
                "sha256": digest,
                "bytes": len(raw),
                "mime_type": obj[5 : obj.index(";")],
            }
        return obj

    def emit(self, event: str, **data):
        with self._lock:
            self.sequence += 1
            item = {
                "seq": self.sequence,
                "session_id": self.session_id,
                "event": event,
                "wall_time": time.time(),
                "monotonic": time.monotonic(),
                **self.externalize(data),
            }
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
                )
            self._events.append(item)
            return item

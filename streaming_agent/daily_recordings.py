"""Ownership and exclusive access for one day's disposable recordings."""

from contextlib import contextmanager
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import uuid


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def sync_directory(path):
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


@contextmanager
def exclusive_lock(path, *, timeout=0):
    # A separate SQLite file provides a process lock on both Linux and Windows.
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=timeout)
    try:
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise ValueError(f"{path.stem} is in use") from exc
            raise
        yield
    finally:
        db.close()


class DailyRecording:
    def __init__(self, run_dir, day, profile_id):
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError("Use YYYY-MM-DD for the recording day")
        self.root = Path(run_dir).resolve() / "daily"
        self.day, self.profile_id = day, profile_id
        self.path = self.root / day
        self.manifest = self.path / "recording.json"

    def lock(self):
        lock_path = self.root / ".locks" / f"{self.day}.sqlite"
        self.require_inside(lock_path)
        return exclusive_lock(lock_path)

    def require_inside(self, path):
        if not path.is_relative_to(self.root) or path.resolve() != path:
            raise ValueError(f"Recording path must be inside its owned directory: {path}")

    def check_profile_path(self, profile_path):
        profile_path = profile_path.resolve()
        if profile_path.is_relative_to(self.root):
            raise ValueError("The durable profile must be outside daily recording storage")

    def identity(self):
        self.require_inside(self.manifest)
        value = json.loads(self.manifest.read_text(encoding="utf-8"))
        ident = value.get("recording_id")
        if (
            value.get("day") != self.day
            or value.get("profile_id") != self.profile_id
            or not isinstance(ident, str)
            or not re.fullmatch(r"[0-9a-f]{32}", ident)
        ):
            raise ValueError("Recording day or profile does not match this partition")
        return ident

    def initialize(self):
        """Open an owned day for recording, under its lock."""
        self.require_inside(self.path)
        if self.manifest.exists():
            self.identity()
        else:
            self.path.mkdir(exist_ok=True)
            if any(self.path.iterdir()):
                raise ValueError("An existing directory without a recording manifest cannot be adopted")
            value = {"day": self.day, "profile_id": self.profile_id, "recording_id": uuid.uuid4().hex}
            write_atomic(self.manifest, json.dumps(value, ensure_ascii=False).encode())
        for name in ("memory", "sessions", "videos"):
            directory = self.path / name
            self.require_inside(directory)
            directory.mkdir(exist_ok=True)

    def remove_published(self, recording_id):
        """Retire the owned day and resume partial cleanup without rerunning Codex."""
        if not re.fullmatch(r"[0-9a-f]{32}", recording_id):
            raise ValueError("Invalid recording identity")
        retired = self.root / ".retired" / f"{self.day}-{recording_id}"
        self.require_inside(self.path)
        self.require_inside(retired)
        if self.path.exists():
            if self.identity() != recording_id or retired.exists():
                raise ValueError("Recording identity changed since profile publication")
            retired.parent.mkdir(exist_ok=True)
            self.path.rename(retired)
            sync_directory(self.root)
            sync_directory(retired.parent)
        if retired.exists():
            shutil.rmtree(retired)
            sync_directory(retired.parent)

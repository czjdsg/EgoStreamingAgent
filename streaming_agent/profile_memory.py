"""Small, user-scoped durable memory, separate from session video evidence."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .consolidated_profile import foreground_profile, profile_path, read_profile, startup_tasks
from .memory import terms


class ProfileMemory:
    enabled = True

    def __init__(self, directory, profile_id="local-user", max_entries=128):
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError("A configured profile_id is required")
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.profile_id, self.max_entries = profile_id, max_entries
        self.consolidated_path = profile_path(directory, profile_id)
        self.db = sqlite3.connect(Path(directory) / "profiles.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS memories (profile TEXT, key TEXT, value TEXT, "
            "category TEXT, source TEXT, version INTEGER, updated REAL, PRIMARY KEY(profile,key))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS memory_changes (id INTEGER PRIMARY KEY, profile TEXT, "
            "key TEXT, operation TEXT, record TEXT, changed REAL)"
        )
        self.db.commit()

    def session_bootstrap(self):
        state = read_profile(self.consolidated_path, self.profile_id)
        return foreground_profile(state), startup_tasks(state)

    def entries(self):
        return [
            {
                "key": row[0],
                "value": row[1],
                "category": row[2],
                "source": json.loads(row[3]),
                "version": row[4],
                "updated_at": row[5],
            }
            for row in self.db.execute(
                "SELECT key,value,category,source,version,updated FROM memories "
                "WHERE profile=? ORDER BY updated DESC,key",
                (self.profile_id,),
            )
        ]

    def index(self, limit=16, max_chars=8000):
        # Bounded bootstrap; full entries remain available through profile_search.
        rows, size = [], 0
        for entry in self.entries():
            item = {k: entry[k] for k in ("key", "value", "category", "version")}
            cost = len(json.dumps(item, ensure_ascii=False))
            if len(rows) >= limit or size + cost > max_chars:
                break
            rows.append(item)
            size += cost
        return {
            "enabled": True,
            "entries": rows,
            "total": len(self.entries()),
            "loaded": len(rows),
        }

    def search(self, query, limit=8):
        query_terms = terms(query)
        rows = [
            (len(query_terms & terms(e["key"] + " " + e["value"])), e)
            for e in self.entries()
        ]
        return [
            e
            for score, e in sorted(rows, key=lambda item: item[0], reverse=True)
            if score > 0
        ][:limit]

    def validate_changes(self, changes):
        keys = {e["key"] for e in self.entries()}
        for change in changes:
            if change["op"] == "remember":
                keys.add(change["key"])
            else:
                keys.discard(change["key"])
        if len(keys) > self.max_entries:
            raise ValueError(
                "Profile memory capacity exceeded; consolidate or forget an entry"
            )

    def apply(self, changes, sources, session_id):
        """An atomic batch; sources must already have passed trusted-input validation."""
        self.validate_changes(changes)
        with self.db:
            for change in changes:
                key, op = change["key"], change["op"]
                source = sources[change["source_input_id"]]
                provenance = {
                    "session_id": session_id,
                    "input_id": source["id"],
                    "input_ids": change.get("source_input_ids", [source["id"]]),
                    "quote": change["source_quote"],
                    "input_text": change.get("source_text", source["text"]),
                    "video_time": source["video_time"],
                }
                old = self.db.execute(
                    "SELECT version FROM memories WHERE profile=? AND key=?",
                    (self.profile_id, key),
                ).fetchone()
                record = {
                    **change,
                    "source": provenance,
                    "version": old[0] + 1 if old else 1,
                }
                if op == "remember":
                    self.db.execute(
                        "INSERT OR REPLACE INTO memories VALUES (?,?,?,?,?,?,?)",
                        (
                            self.profile_id,
                            key,
                            change["value"],
                            change["category"],
                            json.dumps(provenance, ensure_ascii=False),
                            record["version"],
                            time.time(),
                        ),
                    )
                else:
                    self.db.execute(
                        "DELETE FROM memories WHERE profile=? AND key=?",
                        (self.profile_id, key),
                    )
                self.db.execute(
                    "INSERT INTO memory_changes(profile,key,operation,record,changed) VALUES (?,?,?,?,?)",
                    (
                        self.profile_id,
                        key,
                        op,
                        json.dumps(record, ensure_ascii=False),
                        time.time(),
                    ),
                )

    def close(self):
        self.db.close()


class DisabledProfileMemory:
    """No directory creation, DB access, recall, or persistence when switched off."""

    enabled = False

    def __init__(self, profile_id="disabled"):
        self.profile_id = profile_id

    def session_bootstrap(self):
        return [], []

    def entries(self):
        return []

    def index(self, *args, **kwargs):
        return {"enabled": False, "entries": [], "loaded": 0, "total": 0}

    def validate_changes(self, changes):
        if changes:
            raise ValueError("Profile memory is disabled for this run")

    def apply(self, changes, sources, session_id):
        self.validate_changes(changes)

    def search(self, query, limit=8):
        raise ValueError("Profile memory is disabled for this run")

    def close(self):
        pass

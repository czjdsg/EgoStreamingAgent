"""Versioned event memory with full originals and crop-only visual vectors."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import math
import sqlite3
import time
import uuid
from pathlib import Path

from .clients import JSONClient
from .memory_images import crop_frame, decode_image
from .memory_values import normalized, terms


def packed(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def finite_time(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Memory time must be finite nonnegative video seconds")
    return float(value)


def new_id(kind):
    return kind + "_" + uuid.uuid4().hex[:24]


def write_frame_ids(arguments):
    """A cited object view is itself an explicit request to retain its source."""
    view = arguments.get("event", {}).get("object", {}).get("view")
    return list(
        dict.fromkeys(
            [
                arguments["frame_id"],
                *arguments.get("related_frame_ids", []),
                *([view["frame_id"]] if view else []),
            ]
        )
    )


class EvidenceStore:
    def __init__(self, directory, embedding=None, k=8):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "evidence.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS frames (
              session TEXT, id TEXT, ts REAL, path TEXT, mime TEXT, sha256 TEXT,
              vector TEXT, PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS ego_entities (
              session TEXT, id TEXT, kind TEXT, description TEXT, available_at REAL,
              PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS ego_events (
              session TEXT, id TEXT, available_at REAL, PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS ego_entries (
              seq INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, id TEXT,
              event_id TEXT, available_at REAL, written_at REAL, supersedes TEXT,
              body TEXT, vector TEXT, UNIQUE(session,id));
            CREATE INDEX IF NOT EXISTS ego_entries_scope ON ego_entries(session,available_at,event_id);
            CREATE TABLE IF NOT EXISTS ego_views (
              session TEXT, id TEXT, frame_id TEXT, bbox TEXT, vector TEXT,
              available_at REAL, PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS ego_write_receipts (
              session TEXT, operation_id TEXT, request_hash TEXT, result TEXT,
              PRIMARY KEY(session,operation_id));
            CREATE TABLE IF NOT EXISTS ego_meta (key TEXT PRIMARY KEY, value TEXT);
        """)
        if "available_at" not in {
            r[1] for r in self.db.execute("PRAGMA table_info(frames)")
        }:
            self.db.execute("ALTER TABLE frames ADD COLUMN available_at REAL")
            self.db.execute(
                "UPDATE frames SET available_at=ts WHERE available_at IS NULL"
            )
        self.db.commit()
        self.embedding = embedding
        self.http = (
            JSONClient(
                embedding["base_url"],
                api_key_env=embedding.get("api_key_env"),
                api_key_file=embedding.get("api_key_file"),
                timeout=embedding.get("timeout", 300),
                transport_attempts=embedding.get("transport_attempts", 3),
            )
            if embedding
            else None
        )
        if type(k) is not int or not 1 <= k <= 32:
            raise ValueError("retrieval_k must be an integer in 1..32")
        self.k, self.lock = k, asyncio.Lock()

    async def _embed(self, content, query=False):
        instruction = (
            "Given a question or object view from a first-person video, retrieve relevant object views and observed events."
            if query
            else "Represent the user's input."
        )
        response = await self.http.post(
            "/embeddings",
            {
                "model": self.embedding["model"],
                "add_generation_prompt": True,
                "encoding_format": "float",
                "messages": [
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": instruction}],
                        },
                        {"role": "user", "content": content},
                    ]
                ],
            },
        )
        vector = normalized(response["data"][0]["embedding"])
        expected = self.db.execute(
            "SELECT value FROM ego_meta WHERE key='embedding_signature'"
        ).fetchone()
        if expected and expected[0] != packed([self.embedding["model"], len(vector)]):
            raise ValueError(
                "Embedding model/dimensions changed; use a new evidence directory"
            )
        return vector

    def _entity(self, session, ident, cutoff, kind=None, known_ids=None):
        if known_ids is not None and ident not in known_ids:
            raise ValueError("Entity ID was not returned before this model turn")
        row = self.db.execute(
            "SELECT * FROM ego_entities WHERE session=? AND id=? AND available_at<=?",
            (session, ident, cutoff),
        ).fetchone()
        if not row or (kind and row["kind"] != kind):
            raise ValueError("Unknown, future, or wrong-kind entity ID")
        return {
            "entity_id": row["id"],
            "kind": row["kind"],
            "description": row["description"],
        }

    def _frame(self, session, ident, cutoff, frames=()):
        for frame in frames:
            if frame["id"] == ident:
                if finite_time(frame["video_time"]) > cutoff:
                    raise ValueError("Frame exceeds frozen memory cutoff")
                return copy.deepcopy(frame)
        row = self.db.execute(
            "SELECT * FROM frames WHERE session=? AND id=? AND ts<=? AND available_at<=?",
            (session, ident, cutoff, cutoff),
        ).fetchone()
        if row:
            return {
                "id": row["id"],
                "video_time": row["ts"],
                "image": f"data:{row['mime']};base64,"
                + base64.b64encode(Path(row["path"]).read_bytes()).decode(),
            }
        view = self.db.execute(
            "SELECT * FROM ego_views WHERE session=? AND id=? AND available_at<=?",
            (session, ident, cutoff),
        ).fetchone()
        if view:
            return crop_frame(
                self._frame(session, view["frame_id"], cutoff), json.loads(view["bbox"])
            )
        raise ValueError(
            "Frame is neither visible nor saved at this cutoff; retrieve saved evidence first"
        )

    def _entries(self, session, cutoff):
        rows = self.db.execute(
            "SELECT * FROM ego_entries WHERE session=? AND available_at<=? ORDER BY available_at,seq",
            (session, cutoff),
        ).fetchall()
        # A late tool at an older frozen cutoff may branch from an old entry
        # that a newer-cutoff tool has already corrected. Pick one effective
        # revision per original assertion by knowledge cutoff, then commit seq.
        roots, effective = {}, {}
        for row in rows:
            root = roots.get(row["supersedes"], row["supersedes"] or row["id"])
            roots[row["id"]] = root
            effective[root] = row
        return [
            {
                **json.loads(r["body"]),
                "entry_id": r["id"],
                "event_id": r["event_id"],
                "available_at": r["available_at"],
                "seq": r["seq"],
                "vector": json.loads(r["vector"]) if r["vector"] else None,
            }
            for r in effective.values()
        ]

    @staticmethod
    def _group(entries):
        groups = {}
        for entry in entries:
            groups.setdefault(entry["event_id"], []).append(entry)
        result = {}
        for event_id, members in groups.items():
            latest = max(members, key=lambda e: (e["available_at"], e["seq"]))
            result[event_id] = {
                "event_id": event_id,
                "entries": members,
                "object_id": latest.get("object_id"),
                "place_id": latest.get("place_id"),
                "object_ids": sorted(
                    {e["object_id"] for e in members if e.get("object_id")}
                ),
                "place_ids": sorted(
                    {e["place_id"] for e in members if e.get("place_id")}
                ),
                "closed": latest["closed"],
                "time_range": {
                    "start": min(e["start"] for e in members),
                    "end": max(e["end"] for e in members),
                },
            }
        return result

    def _event(self, session, ident, cutoff, known_ids=None):
        if known_ids is not None and ident not in known_ids:
            raise ValueError("Event ID was not returned before this model turn")
        event = self._group(self._entries(session, cutoff)).get(ident)
        if event is None:
            raise ValueError("Unknown or future event ID")
        return event

    def validate_call(self, kind, session, args, frames, cutoff, known_ids=None):
        """Read-only preflight; repeated under the write lock before committing."""
        cutoff = finite_time(cutoff)
        if kind == "keyframe_write":
            supplied = {f["id"]: f for f in frames}
            evidence_ids = write_frame_ids(args)
            for fid in evidence_ids:
                if fid not in supplied:
                    raise ValueError(
                        "Keyframe must be an original image in the current context; retrieve compressed images first"
                    )
                frame = self._frame(session, fid, cutoff, frames)
                if frame.get("source_frame_id") and frame["source_frame_id"] != fid:
                    raise ValueError(
                        "Save the original source frame, not a derived crop"
                    )
                raw, _ = decode_image(frame["image"])
                old = self.db.execute(
                    "SELECT sha256,ts FROM frames WHERE session=? AND id=?",
                    (session, fid),
                ).fetchone()
                if old and (old[0], old[1]) != (
                    hashlib.sha256(raw).hexdigest(),
                    frame["video_time"],
                ):
                    raise ValueError("Stored frame ID conflict")
            patch = args.get("event")
            if not patch:
                return
            old_event = (
                self._event(session, patch["event_id"], cutoff, known_ids)
                if patch.get("event_id")
                else None
            )
            target = patch.get("corrects_entry_id")
            if target:
                if known_ids is not None and target not in known_ids:
                    raise ValueError("Entry ID was not returned before this model turn")
                if not old_event or not any(
                    e["entry_id"] == target for e in old_event["entries"]
                ):
                    raise ValueError(
                        "Correction must target a currently effective entry in this event"
                    )
            for key in ("object", "place"):
                entity = patch.get(key, {})
                if "entity_id" in entity:
                    self._entity(session, entity["entity_id"], cutoff, key, known_ids)
            view = patch.get("object", {}).get("view")
            if view:
                crop_frame(supplied[view["frame_id"]], view["bbox_1000"])
            if (
                patch.get("state_changes")
                and not patch.get("object")
                and not (old_event and old_event.get("object_id"))
            ):
                raise ValueError("State changes need an observed object")
        elif kind == "memory_retrieve":
            filters = args.get("filters", {})
            for key, entity_kind in (("object_id", "object"), ("place_id", "place")):
                if key in filters:
                    self._entity(session, filters[key], cutoff, entity_kind, known_ids)
            if filters.get("event_id"):
                self._event(session, filters["event_id"], cutoff, known_ids)
            if filters.get("relative_to"):
                anchor = filters["relative_to"]
                event = self._event(session, anchor["event_id"], cutoff, known_ids)
                if anchor["relation"] == "after" and not event["closed"]:
                    raise ValueError(
                        "anchor_not_closed: wait for an observed end or use an explicit time range"
                    )
            window = filters.get("time_range", {})
            start, end = (
                finite_time(window.get("start", 0)),
                finite_time(window.get("end", cutoff)),
            )
            if start > end:
                raise ValueError("Memory time range start exceeds end")
            if args.get("image_query"):
                ref = args["image_query"]
                if ref["frame_id"] not in {f["id"] for f in frames}:
                    raise ValueError(
                        "image_query requires a visible original; use memory_inspect before choosing a box"
                    )
                crop_frame(
                    self._frame(session, ref["frame_id"], cutoff, frames),
                    ref["bbox_1000"],
                )
                if not self.http:
                    raise ValueError(
                        "image_query requires a configured visual embedding service"
                    )
        elif kind == "memory_inspect":
            if set(args) != {"frame_ids"}:
                raise ValueError(
                    "memory_inspect accepts frame_ids only; use image_crop after seeing the original"
                )
            for fid in args["frame_ids"]:
                frame = self._frame(session, fid, cutoff, frames)
                if frame.get("source_frame_id") and frame["source_frame_id"] != fid:
                    raise ValueError(
                        "memory_inspect needs original frame IDs; use the derived image's source_frame_id"
                    )

    def _resolve_entity(self, session, spec, kind, cutoff, fallback):
        if not spec:
            return fallback, None
        if spec.get("entity_id"):
            return spec["entity_id"], None
        ident = new_id(kind)
        return ident, {
            "entity_id": ident,
            "kind": kind,
            "description": spec["description"],
            "available_at": cutoff,
        }

    async def write(
        self,
        session_id,
        frame=None,
        *,
        arguments=None,
        frames=None,
        cutoff=None,
        operation_id=None,
        task_id=None,
        known_ids=None,
    ):
        frames = frames if frames is not None else [frame]
        args = arguments or {"frame_id": frame["id"]}
        cutoff = finite_time(
            cutoff if cutoff is not None else max(f["video_time"] for f in frames)
        )
        selected_ids = write_frame_ids(args)
        supplied = {f["id"]: f for f in frames}
        fingerprint = hashlib.sha256(
            packed(
                {
                    "arguments": args,
                    "cutoff": cutoff,
                    "task_id": task_id,
                    "frames": {
                        fid: hashlib.sha256(supplied[fid]["image"].encode()).hexdigest()
                        for fid in selected_ids
                        if fid in supplied
                    },
                }
            ).encode()
        ).hexdigest()
        async with self.lock:
            if operation_id:
                receipt = self.db.execute(
                    "SELECT request_hash,result FROM ego_write_receipts WHERE session=? AND operation_id=?",
                    (session_id, operation_id),
                ).fetchone()
                if receipt:
                    if receipt[0] != fingerprint:
                        raise ValueError(
                            "Memory operation ID reused with different input"
                        )
                    return json.loads(receipt[1])
            self.validate_call(
                "keyframe_write", session_id, args, frames, cutoff, known_ids
            )
            patch = args.get("event")
            body, event_id, entry_id, event_vector, view, view_vector = (
                None,
                None,
                None,
                None,
                None,
                None,
            )
            new_entities = []
            if patch:
                old = (
                    self._event(session_id, patch["event_id"], cutoff, known_ids)
                    if patch.get("event_id")
                    else None
                )
                event_id = old["event_id"] if old else new_id("event")
                entry_id = new_id("entry")
                correcting = (
                    next(
                        (
                            e
                            for e in old["entries"]
                            if e["entry_id"] == patch.get("corrects_entry_id")
                        ),
                        None,
                    )
                    if old
                    else None
                )
                body = {
                    k: copy.deepcopy(v)
                    for k, v in (correcting or {}).items()
                    if k
                    not in {"entry_id", "event_id", "available_at", "seq", "vector"}
                }
                if not correcting:
                    body = {
                        "actor": "unknown",
                        "certainty": "observed",
                        "state_changes": [],
                        "frame_ids": selected_ids,
                        "start": min(supplied[f]["video_time"] for f in selected_ids),
                        "end": max(supplied[f]["video_time"] for f in selected_ids),
                        "view_ids": [],
                        "task_id": task_id,
                    }
                else:
                    body["frame_ids"] = list(
                        dict.fromkeys([*body["frame_ids"], *selected_ids])
                    )
                for key in ("text", "actor", "action", "state_changes", "certainty"):
                    if key in patch:
                        body[key] = copy.deepcopy(patch[key])
                body["closed"] = patch.get("closed", old["closed"] if old else True)
                for kind in ("object", "place"):
                    fallback = body.get(kind + "_id") or (
                        old.get(kind + "_id") if old else None
                    )
                    ident, created = self._resolve_entity(
                        session_id, patch.get(kind), kind, cutoff, fallback
                    )
                    body[kind + "_id"] = ident
                    if created:
                        new_entities.append(created)
                if patch.get("object", {}).get("view"):
                    spec = patch["object"]["view"]
                    view = crop_frame(supplied[spec["frame_id"]], spec["bbox_1000"])
                    body["view_ids"] = list(
                        dict.fromkeys([*body.get("view_ids", []), view["id"]])
                    )
                descriptors = []
                for kind in ("object", "place"):
                    ident = body.get(kind + "_id")
                    if ident:
                        entity = next(
                            (e for e in new_entities if e["entity_id"] == ident), None
                        ) or self._entity(session_id, ident, cutoff)
                        descriptors.append(kind + ": " + entity["description"])
                body["retrieval_text"] = "\n".join(
                    [
                        body["text"],
                        *descriptors,
                        body.get("action", ""),
                        packed(body["state_changes"]),
                    ]
                )
                if self.http:
                    # No full-frame visual embedding, including legacy/no-box writes.
                    if view:
                        existing = self.db.execute(
                            "SELECT vector FROM ego_views WHERE session=? AND id=?",
                            (session_id, view["id"]),
                        ).fetchone()
                        view_vector = (
                            json.loads(existing[0])
                            if existing and existing[0]
                            else await self._embed(
                                [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": view["image"]},
                                    }
                                ]
                            )
                        )
                    event_vector = await self._embed(
                        [{"type": "text", "text": body["retrieval_text"]}]
                    )
                    if view_vector is not None and len(view_vector) != len(
                        event_vector
                    ):
                        raise ValueError(
                            "Embedding dimensions differ between object view and event text"
                        )
            existed = (
                self.db.execute(
                    "SELECT 1 FROM frames WHERE session=? AND id=?",
                    (session_id, args["frame_id"]),
                ).fetchone()
                is not None
            )
            saved = []
            with self.db:
                for fid in selected_ids:
                    source = supplied[fid]
                    raw, mime = decode_image(source["image"])
                    digest = hashlib.sha256(raw).hexdigest()
                    path = self.directory / digest
                    if not path.exists():
                        temporary = path.with_name(path.name + ".tmp")
                        temporary.write_bytes(raw)
                        temporary.replace(path)
                    elif path.read_bytes() != raw:
                        raise ValueError("Saved evidence hash conflict")
                    self.db.execute(
                        "INSERT INTO frames(session,id,ts,path,mime,sha256,vector,available_at) VALUES(?,?,?,?,?,?,NULL,?) "
                        "ON CONFLICT(session,id) DO UPDATE SET available_at=MIN(frames.available_at,excluded.available_at)",
                        (
                            session_id,
                            fid,
                            source["video_time"],
                            str(path),
                            mime,
                            digest,
                            cutoff,
                        ),
                    )
                    saved.append(
                        {
                            "id": fid,
                            "video_time": source["video_time"],
                            "sha256": digest,
                        }
                    )
                if patch:
                    for entity in new_entities:
                        self.db.execute(
                            "INSERT INTO ego_entities VALUES(?,?,?,?,?)",
                            (
                                session_id,
                                entity["entity_id"],
                                entity["kind"],
                                entity["description"],
                                cutoff,
                            ),
                        )
                    self.db.execute(
                        "INSERT OR IGNORE INTO ego_events VALUES(?,?,?)",
                        (session_id, event_id, cutoff),
                    )
                    self.db.execute(
                        "INSERT INTO ego_entries(session,id,event_id,available_at,written_at,supersedes,body,vector) VALUES(?,?,?,?,?,?,?,?)",
                        (
                            session_id,
                            entry_id,
                            event_id,
                            cutoff,
                            time.time(),
                            patch.get("corrects_entry_id"),
                            packed(body),
                            packed(event_vector) if event_vector is not None else None,
                        ),
                    )
                    if view:
                        self.db.execute(
                            "INSERT INTO ego_views VALUES(?,?,?,?,?,?) ON CONFLICT(session,id) DO UPDATE SET "
                            "available_at=MIN(ego_views.available_at,excluded.available_at),vector=COALESCE(ego_views.vector,excluded.vector)",
                            (
                                session_id,
                                view["id"],
                                view["source_frame_id"],
                                packed(view["bbox_1000"]),
                                packed(view_vector)
                                if view_vector is not None
                                else None,
                                cutoff,
                            ),
                        )
                    if event_vector is not None:
                        self.db.execute(
                            "INSERT OR IGNORE INTO ego_meta VALUES('embedding_signature',?)",
                            (packed([self.embedding["model"], len(event_vector)]),),
                        )
                result = {
                    "frame_id": args["frame_id"],
                    "sha256": saved[0]["sha256"],
                    "video_time": saved[0]["video_time"],
                    "already_present": existed,
                    "saved_frames": saved,
                    "indexed": view_vector is not None,
                    "visual_index_source": "object_crop",
                    "event_text_indexed": event_vector is not None,
                }
                if patch:
                    result.update(
                        event_id=event_id,
                        entry_id=entry_id,
                        entities=[
                            {k: v for k, v in e.items() if k != "available_at"}
                            for e in new_entities
                        ],
                    )
                    for kind in ("object", "place"):
                        if body.get(kind + "_id"):
                            result[kind + "_id"] = body[kind + "_id"]
                    result["object_views"] = (
                        [
                            {k: v for k, v in view.items() if k != "image"}
                            | {
                                "entity_id": body["object_id"],
                                "indexed": view_vector is not None,
                            }
                        ]
                        if view
                        else []
                    )
                if not view:
                    result["visual_index_note"] = (
                        "No object box was written; original saved without a full-frame visual vector."
                    )
                if operation_id:
                    self.db.execute(
                        "INSERT INTO ego_write_receipts VALUES(?,?,?,?)",
                        (session_id, operation_id, fingerprint, packed(result)),
                    )
            return result

    def _filtered(self, session, cutoff, filters):
        all_events = self._group(self._entries(session, cutoff))
        window = filters.get("time_range", {})
        start, end = (
            float(window.get("start", 0)),
            min(float(window.get("end", cutoff)), cutoff),
        )
        anchor = filters.get("relative_to")
        anchor_event = all_events.get(anchor["event_id"]) if anchor else None
        selected = []
        for event in all_events.values():
            if filters.get("event_id") and event["event_id"] != filters["event_id"]:
                continue
            entries = []
            for e in event["entries"]:
                if e["start"] < start or e["end"] > end:
                    continue
                if any(
                    filters.get(k) and e.get(k) != filters[k]
                    for k in ("object_id", "place_id")
                ):
                    continue
                if anchor_event:
                    a, b = (
                        anchor_event["time_range"]["start"],
                        anchor_event["time_range"]["end"],
                    )
                    relation = anchor["relation"]
                    if (
                        (relation == "after" and e["start"] <= b)
                        or (relation == "before" and e["end"] >= a)
                        or (relation == "overlaps" and (e["end"] < a or e["start"] > b))
                    ):
                        continue
                entries.append(e)
            if entries:
                selected.append(
                    {
                        **event,
                        "entries": entries,
                        "matched_time_range": {
                            "start": min(e["start"] for e in entries),
                            "end": max(e["end"] for e in entries),
                        },
                    }
                )
        return selected, start, end

    @staticmethod
    def _similarity(left, right):
        if len(left) != len(right):
            raise ValueError(
                "Embedding dimensions changed; use a new evidence directory"
            )
        return sum(a * b for a, b in zip(left, right))

    async def search(
        self,
        session_id,
        query=None,
        cutoff=None,
        *,
        arguments=None,
        frames=(),
        known_ids=None,
        image_budget=None,
    ):
        args = arguments if arguments is not None else {"query": query}
        cutoff = finite_time(cutoff)
        async with self.lock:
            self.validate_call(
                "memory_retrieve", session_id, args, frames, cutoff, known_ids
            )
            events, start, end = self._filtered(
                session_id, cutoff, args.get("filters", {})
            )
            by_id = {e["event_id"]: e for e in events}
            scores = {eid: 0.0 for eid in by_id}
            sources = {eid: set() for eid in by_id}
            visual_hits = {eid: [] for eid in by_id}
            limit = args.get("limit", self.k)
            semantic = bool(args.get("query") or args.get("image_query"))
            text_vector = (
                await self._embed([{"type": "text", "text": args["query"]}], query=True)
                if self.http and args.get("query") and events
                else None
            )
            image_vector, query_view = None, None
            if args.get("image_query"):
                spec = args["image_query"]
                query_view = crop_frame(
                    self._frame(session_id, spec["frame_id"], cutoff, frames),
                    spec["bbox_1000"],
                )
                image_vector = await self._embed(
                    [{"type": "image_url", "image_url": {"url": query_view["image"]}}],
                    query=True,
                )

            def add_ranking(ranking, source):
                # Reciprocal ranks combine modalities without treating their raw
                # similarity values as calibrated or directly interchangeable.
                ranked = sorted(ranking, key=lambda pair: (-pair[1], pair[0]))[
                    : max(24, limit * 3)
                ]
                for rank, (eid, _) in enumerate(ranked):
                    scores[eid] += 1.0 / (60 + rank + 1)
                    sources[eid].add(source)

            if args.get("query"):
                words = terms(args["query"])
                lexical = [
                    (
                        e["event_id"],
                        max(
                            (
                                len(words & terms(x["retrieval_text"]))
                                / max(1, len(words))
                                for x in e["entries"]
                            ),
                            default=0,
                        ),
                    )
                    for e in events
                ]
                add_ranking(
                    [(eid, score) for eid, score in lexical if score > 0],
                    "event_lexical",
                )
            if text_vector:
                ranking = [
                    (
                        e["event_id"],
                        max(
                            (
                                self._similarity(text_vector, x["vector"])
                                for x in e["entries"]
                                if x["vector"] is not None
                            ),
                            default=-1,
                        ),
                    )
                    for e in events
                ]
                add_ranking(
                    [(eid, score) for eid, score in ranking if score > 0],
                    "event_text_vector",
                )
            visual_query = image_vector if image_vector is not None else text_vector
            if visual_query is not None:
                views = {
                    r["id"]: r
                    for r in self.db.execute(
                        "SELECT * FROM ego_views WHERE session=? AND available_at<=? AND vector IS NOT NULL",
                        (session_id, cutoff),
                    )
                }
                ranking = []
                for event in events:
                    hits = []
                    for vid in dict.fromkeys(
                        v
                        for entry in event["entries"]
                        for v in entry.get("view_ids", [])
                    ):
                        row = views.get(vid)
                        if row is None:
                            continue
                        source_frame = self._frame(session_id, row["frame_id"], cutoff)
                        if not start <= source_frame["video_time"] <= end:
                            continue
                        similarity = self._similarity(
                            visual_query, json.loads(row["vector"])
                        )
                        if similarity > 0:
                            hits.append(
                                {
                                    "view_id": vid,
                                    "source_frame_id": row["frame_id"],
                                    "bbox_1000": json.loads(row["bbox"]),
                                    "score": similarity,
                                }
                            )
                    if hits:
                        visual_hits[event["event_id"]] = sorted(
                            hits, key=lambda x: -x["score"]
                        )
                        ranking.append(
                            (event["event_id"], max(h["score"] for h in hits))
                        )
                add_ranking(ranking, "object_crop_vector")
            if not semantic:
                for eid in scores:
                    scores[eid] = 1.0
                    sources[eid].add("structured_filter")
            else:
                seeds = sorted(
                    (eid for eid in scores if scores[eid] > 0),
                    key=lambda eid: -scores[eid],
                )[:limit]
                seed_scores = {eid: scores[eid] for eid in seeds}
                # Relations come from explicit entity references, not a similarity-based merge.
                for seed in seeds:
                    object_ids = {
                        x["object_id"]
                        for x in by_id[seed]["entries"]
                        if x.get("object_id")
                    }
                    for eid, event in by_id.items():
                        if eid != seed and object_ids.intersection(
                            x.get("object_id") for x in event["entries"]
                        ):
                            scores[eid] = max(scores[eid], seed_scores[seed] * 0.45)
                            sources[eid].add("object_relation")
                neighbors = args.get("neighbors", 0)
                if neighbors:
                    ordered = sorted(
                        by_id, key=lambda eid: (by_id[eid]["time_range"]["start"], eid)
                    )
                    for seed in seeds:
                        index = ordered.index(seed)
                        for eid in ordered[
                            max(0, index - neighbors) : index + neighbors + 1
                        ]:
                            if eid != seed:
                                scores[eid] = max(scores[eid], seed_scores[seed] * 0.35)
                                sources[eid].add("temporal_neighbor")
            matching = [e for e in events if scores[e["event_id"]] > 0]
            order = args.get("order", "relevance")
            if order == "earliest":
                matching.sort(
                    key=lambda e: (e["matched_time_range"]["start"], e["event_id"])
                )
            elif order == "latest":
                matching.sort(
                    key=lambda e: (-e["matched_time_range"]["end"], e["event_id"])
                )
            else:
                matching.sort(
                    key=lambda e: (
                        -scores[e["event_id"]],
                        -e["matched_time_range"]["end"],
                        e["event_id"],
                    )
                )
            chosen = matching[:limit]
            output_events, evidence = [], {}
            anchor = args.get("filters", {}).get("relative_to")
            anchor_range = (
                self._event(session_id, anchor["event_id"], cutoff)["time_range"]
                if anchor
                else None
            )
            for event in chosen:
                public = {
                    k: copy.deepcopy(v) for k, v in event.items() if k != "entries"
                }
                public["entries"] = [
                    {
                        k: copy.deepcopy(v)
                        for k, v in entry.items()
                        if k not in {"vector", "retrieval_text", "seq"}
                    }
                    for entry in event["entries"]
                ]
                public["frame_ids"] = list(
                    dict.fromkeys(
                        fid for entry in event["entries"] for fid in entry["frame_ids"]
                    )
                )
                public.update(
                    score=scores[event["event_id"]],
                    match_sources=sorted(sources[event["event_id"]]),
                    object_views=visual_hits[event["event_id"]],
                )
                output_events.append(public)
                for fid in public["frame_ids"]:
                    original = self._frame(session_id, fid, cutoff)
                    ts = original["video_time"]
                    relative_match = (
                        not anchor
                        or (anchor["relation"] == "after" and ts > anchor_range["end"])
                        or (
                            anchor["relation"] == "before"
                            and ts < anchor_range["start"]
                        )
                        or (
                            anchor["relation"] == "overlaps"
                            and anchor_range["start"] <= ts <= anchor_range["end"]
                        )
                    )
                    if start <= ts <= end and relative_match:
                        evidence.setdefault(fid, original)
            # No-embedder compatibility is explicitly unranked, never a hidden
            # full-frame vector fallback. Normal indexed stores do not use it.
            legacy = False
            if (
                not events
                and not self.http
                and not args.get("filters")
                and not args.get("image_query")
            ):
                rows = self.db.execute(
                    "SELECT id FROM frames WHERE session=? AND ts<=? AND available_at<=? ORDER BY ts DESC LIMIT ?",
                    (session_id, cutoff, cutoff, limit),
                ).fetchall()
                evidence = {r[0]: self._frame(session_id, r[0], cutoff) for r in rows}
                legacy = bool(evidence)
            budget = min(self.k, image_budget if image_budget is not None else self.k)
            attached = (
                list(evidence.values())[:budget]
                if args.get("include_images", True)
                else []
            )
            result = {
                "events": output_events,
                "frames": sorted(attached, key=lambda f: f["video_time"]),
                "evidence_frame_ids": list(evidence),
                "cutoff": cutoff,
                "applied_time_range": {"start": start, "end": end}
                if start <= end
                else None,
                "visual_method": "recency_unranked"
                if legacy
                else "object_crop_embedding"
                if self.http
                else "disabled",
                "visual_index_source": "object_crop",
                "coverage": "ranked_candidates" if semantic else "filtered_records",
                "total_matches": None if semantic else len(matching),
                "truncated": len(matching) > limit,
                "images_truncated": args.get("include_images", True)
                and len(evidence) > len(attached),
            }
            if query_view:
                result["query_view"] = {
                    k: v for k, v in query_view.items() if k != "image"
                }
            return result

    async def inspect(
        self,
        session_id,
        arguments,
        cutoff,
        *,
        frames=(),
        known_ids=None,
        image_budget=None,
    ):
        cutoff = finite_time(cutoff)
        async with self.lock:
            self.validate_call(
                "memory_inspect", session_id, arguments, frames, cutoff, known_ids
            )
            selected = {}
            for fid in arguments["frame_ids"]:
                original = self._frame(session_id, fid, cutoff, frames)
                selected[original["id"]] = original
            budget = min(self.k, image_budget if image_budget is not None else self.k)
            return {
                "frames": list(selected.values())[:budget],
                "cutoff": cutoff,
                "requested_views": [
                    {k: v for k, v in frame.items() if k != "image"}
                    for frame in selected.values()
                ],
                "images_truncated": len(selected) > budget,
            }

    async def close(self):
        self.db.close()
        if self.http:
            await self.http.close()

"""Causal activity trees with optional frame evidence and cached embeddings.

Hierarchy: activity -> phase -> action -> observation (text or original frame).
Entities are shared references on observations, never copied subtrees. Bounds are
computed from descendant observations in the requested snapshot. Identity and topology
are owned by this module; the foreground supplies semantic labels/boundary frames.
"""

from __future__ import annotations

from contextlib import contextmanager

import bisect
import copy
import hashlib
import json
import os
import time
import unicodedata

from .evidence_store import EvidenceStore, finite_time, packed
from .memory_images import crop_frame, decode_image
from .memory_values import normalized, terms
from .memory_recording import validate_hierarchy_labels
from .real_time import epoch, iso, wall_window


LEVELS = ("activity", "phase", "action")
_ALL_HISTORY = object()  # Direct storage APIs; live tools always supply a cutoff.
UNKNOWN = {
    "activity": "Unclassified activity",
    "phase": "Unclassified phase",
    "action": "Unclassified action",
}


class MemoryCoverageError(ValueError):
    """A proposed review is incomplete; its transaction must not be committed."""

    code = "memory_coverage_incomplete"

    def __init__(self, frames):
        preview = [
            {"frame_id": row["frame_id"], "video_time": row["ts"]}
            for row in frames[:32]
        ]
        message = (
            f"Memory review leaves {len(frames)} observed frame(s) without a complete named activity/phase/action path: "
            + ", ".join(row["frame_id"] for row in frames[:32])
        )
        super().__init__(message)
        self.issues = [
            {
                "path": "memory",
                "code": self.code,
                "message": message,
                "hint": "Cover the entire memory_update interval. Keep an existing active path for unchanged frames, or add an initial record describing the earlier observed state before a later start_frame_id. Do not move a later event backward merely to fill a gap. Image evidence may still use a later frame_id; a text record does not need an image.",
                "uncovered_frames": preview,
                "uncovered_count": len(frames),
                "truncated": len(frames) > 32,
            }
        ]


def name_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def pool(vectors):
    unique = {tuple(v): v for v in vectors if v}
    if not unique:
        return None
    values = list(unique.values())
    if len(values) == 1:
        return values[0]
    if len({len(v) for v in values}) != 1:
        raise ValueError("Hierarchy embedding dimensions differ")
    total = [sum(column) for column in zip(*values)]
    return normalized(total) if any(total) else None


def dot(left, right):
    if not left or not right:
        return 0.0
    if len(left) != len(right):
        raise ValueError("Query/index embedding dimensions differ")
    return sum(a * b for a, b in zip(left, right))


class HierarchicalMemory(EvidenceStore):
    def __init__(
        self,
        directory,
        embedding=None,
        k=8,
        *,
        real_time_enabled=False,
        real_time_injection=False,
        timezone="Asia/Shanghai",
    ):
        super().__init__(directory, embedding, k)
        self._savepoint_counter = 0
        self.clock = dict(
            enabled=real_time_enabled, inject=real_time_injection, zone=timezone
        )
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS hm_counters(session TEXT,kind TEXT,n INTEGER,PRIMARY KEY(session,kind));
            CREATE TABLE IF NOT EXISTS hm_nodes(session TEXT,id TEXT,kind TEXT,parent TEXT,label TEXT,
                place_id TEXT,available_at REAL,PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS hm_labels(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                session TEXT,node_id TEXT,label TEXT,available_at REAL);
            CREATE INDEX IF NOT EXISTS hm_labels_version ON hm_labels(session,node_id,available_at,seq);
            CREATE TABLE IF NOT EXISTS hm_marks(seq INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT,
                boundary REAL,after_frame INTEGER,action_id TEXT,available_at REAL);
            CREATE INDEX IF NOT EXISTS hm_marks_time ON hm_marks(session,boundary,available_at);
            CREATE TABLE IF NOT EXISTS hm_frames(session TEXT,id TEXT,frame_id TEXT,ts REAL,
                available_at REAL,captured_at REAL,PRIMARY KEY(session,id),UNIQUE(session,frame_id));
            CREATE INDEX IF NOT EXISTS hm_frames_video ON hm_frames(session,ts,available_at);
            CREATE INDEX IF NOT EXISTS hm_frames_wall ON hm_frames(session,captured_at,available_at);
            CREATE TABLE IF NOT EXISTS hm_text_observations(session TEXT,id TEXT,action_id TEXT,
                ts REAL,available_at REAL,captured_at REAL,note TEXT,entities TEXT,PRIMARY KEY(session,id));
            CREATE INDEX IF NOT EXISTS hm_text_video ON hm_text_observations(session,ts,available_at);
            CREATE INDEX IF NOT EXISTS hm_text_wall ON hm_text_observations(session,captured_at,available_at);
            CREATE TABLE IF NOT EXISTS hm_aliases(session TEXT,kind TEXT,name TEXT,entity_id TEXT,
                available_at REAL,PRIMARY KEY(session,kind,name,entity_id));
            CREATE TABLE IF NOT EXISTS hm_annotations(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                session TEXT,frame_id TEXT,note TEXT,entities TEXT,available_at REAL);
            CREATE INDEX IF NOT EXISTS hm_annotation_scope ON hm_annotations(session,available_at,frame_id);
            CREATE TABLE IF NOT EXISTS hm_crops(session TEXT,id TEXT,frame_id TEXT,entity_id TEXT,
                bbox TEXT,available_at REAL,PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS hm_vectors(key TEXT PRIMARY KEY,vector TEXT);
            CREATE TABLE IF NOT EXISTS hm_node_vectors(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                session TEXT,node_id TEXT,available_at REAL,text_key TEXT,visual_key TEXT);
            CREATE INDEX IF NOT EXISTS hm_vector_version ON hm_node_vectors(session,node_id,available_at,seq);
            CREATE TABLE IF NOT EXISTS hm_receipts(session TEXT,operation_id TEXT,fingerprint TEXT,
                result TEXT,PRIMARY KEY(session,operation_id));
        """)
        if self.db.execute("SELECT count(*) FROM ego_events").fetchone()[0]:
            self.db.close()
            raise ValueError(
                "Use a fresh hierarchy directory; flat legacy events are not silently assigned invented parents"
            )
        self.db.commit()

    @contextmanager
    def atomic(self):
        # Nested savepoints keep a whole model turn atomic, including ID counters.
        self._savepoint_counter += 1
        name = f"memory_txn_{self._savepoint_counter}"
        self.db.execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            self.db.execute(f"ROLLBACK TO {name}")
            self.db.execute(f"RELEASE {name}")
            raise
        else:
            self.db.execute(f"RELEASE {name}")

    def _id(self, session, kind):
        row = self.db.execute(
            "SELECT n FROM hm_counters WHERE session=? AND kind=?", (session, kind)
        ).fetchone()
        number = row[0] + 1 if row else 1
        self.db.execute(
            "INSERT OR REPLACE INTO hm_counters VALUES(?,?,?)", (session, kind, number)
        )
        return f"{kind}_{number}"

    def _node(self, session, kind, parent, label, cutoff, place=None):
        # No storage path may create synthetic activity/phase/action labels.
        validate_hierarchy_labels({level: label for level in LEVELS}, 0)
        ident = self._id(session, kind)
        self.db.execute(
            "INSERT INTO hm_nodes VALUES(?,?,?,?,?,?,?)",
            (session, ident, kind, parent, label, place, cutoff),
        )
        return ident

    def _marks(self, session, cutoff):
        rows = [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM hm_marks WHERE session=? AND available_at<=? ORDER BY boundary,after_frame,seq",
                (session, cutoff),
            )
        ]
        return rows, [(r["boundary"], r["after_frame"], r["seq"]) for r in rows]

    @staticmethod
    def _at(marks, keys, at, *, current=False):
        index = bisect.bisect_right(keys, (at, 1 if current else 0, float("inf"))) - 1
        return marks[index]["action_id"] if index >= 0 else None

    def _path(self, session, action, cutoff):
        result = []
        while action:
            row = self.db.execute(
                "SELECT * FROM hm_nodes WHERE session=? AND id=? AND available_at<=?",
                (session, action, cutoff),
            ).fetchone()
            if row is None:
                raise ValueError("Missing or future hierarchy parent")
            value = dict(row)
            label = self.db.execute(
                "SELECT label FROM hm_labels WHERE session=? AND node_id=? AND available_at<=? ORDER BY available_at DESC,seq DESC LIMIT 1",
                (session, action, cutoff),
            ).fetchone()
            if label:
                value["label"] = label[0]
            result.append(value)
            action = row["parent"]
        return list(reversed(result))

    def observe_frames(
        self,
        session,
        frames,
        cutoff,
        capture_times=None,
        *,
        refresh=True,
        include_hierarchy=True,
    ):
        """Archive every accepted camera frame, without a model/embedding call."""
        cutoff = finite_time(cutoff)
        capture_times = capture_times or {}
        added = False
        with self.atomic():
            for frame in frames:
                if (
                    frame.get("source_frame_id")
                    and frame["source_frame_id"] != frame["id"]
                ):
                    continue
                at = finite_time(frame["video_time"])
                if at > cutoff:
                    raise ValueError("Frame exceeds observation cutoff")
                raw, mime = decode_image(frame["image"])
                digest = hashlib.sha256(raw).hexdigest()
                old = self.db.execute(
                    "SELECT sha256,ts FROM frames WHERE session=? AND id=?",
                    (session, frame["id"]),
                ).fetchone()
                if old and (old["sha256"], old["ts"]) != (digest, at):
                    raise ValueError("Stored frame identity conflict")
                if not old:
                    target = self.directory / digest
                    trace_asset = self.directory.parent / "trace" / "assets" / digest
                    if not target.exists():
                        if trace_asset.exists() and trace_asset.read_bytes() == raw:
                            try:
                                os.link(trace_asset, target)
                            except OSError:
                                target.write_bytes(raw)
                        else:
                            target.write_bytes(raw)
                    self.db.execute(
                        "INSERT INTO frames(session,id,ts,path,mime,sha256,vector,available_at) VALUES(?,?,?,?,?,?,NULL,?)",
                        (session, frame["id"], at, str(target), mime, digest, cutoff),
                    )
                if (
                    include_hierarchy
                    and not self.db.execute(
                        "SELECT 1 FROM hm_frames WHERE session=? AND frame_id=?",
                        (session, frame["id"]),
                    ).fetchone()
                ):
                    added = True
                    wall = (
                        capture_times.get(frame["id"])
                        if self.clock["enabled"]
                        else None
                    )
                    self.db.execute(
                        "INSERT INTO hm_frames VALUES(?,?,?,?,?,?)",
                        (
                            session,
                            self._id(session, "observation"),
                            frame["id"],
                            at,
                            cutoff,
                            wall,
                        ),
                    )
        if (
            refresh
            and added
            and self.db.execute("SELECT 1 FROM hm_vectors LIMIT 1").fetchone()
        ):
            self.refresh_indexes(session, cutoff)

    def _entity_for(self, session, spec, kind, cutoff, *, create=False):
        if spec.get("id"):
            if spec.get("new_instance"):
                raise ValueError("new_instance needs a name, not an existing ID")
            return self._entity(session, spec["id"], cutoff, kind)["entity_id"]
        name = spec["name"].strip()
        if not name:
            raise ValueError("Entity name cannot be blank")
        matches = self.db.execute(
            "SELECT entity_id FROM hm_aliases WHERE session=? AND kind=? AND name=? AND available_at<=?",
            (session, kind, name_key(name), cutoff),
        ).fetchall()
        if not spec.get("new_instance"):
            if len(matches) > 1:
                raise ValueError(
                    "Entity name is ambiguous; use a returned entity ID or a distinct per-instance name"
                )
            if matches:
                return matches[0][0]
        if not create:
            return None
        ident = self._id(session, kind)
        self.db.execute(
            "INSERT INTO ego_entities VALUES(?,?,?,?,?)",
            (session, ident, kind, name, cutoff),
        )
        self.db.execute(
            "INSERT INTO hm_aliases VALUES(?,?,?,?,?)",
            (session, kind, name_key(name), ident, cutoff),
        )
        return ident

    def _check_reference(self, session, ident, cutoff, known_ids=None):
        if known_ids is not None and ident not in known_ids:
            raise ValueError(
                "Use an ID returned in memory_state, the hierarchy catalog or a completed tool result"
            )
        exists = any(
            self.db.execute(
                f"SELECT 1 FROM {table} WHERE session=? AND id=? AND available_at<=?",
                (session, ident, cutoff),
            ).fetchone()
            for table in (
                "hm_nodes",
                "hm_frames",
                "hm_text_observations",
                "ego_entities",
            )
        )
        if not exists:
            raise ValueError("Unknown, other-session or future memory ID")

    def validate_call(self, kind, session, args, frames, cutoff, known_ids=None):
        cutoff = finite_time(cutoff)
        if kind == "memory_record":
            if args.get("refine") and args.get("new") == args["refine"]:
                raise ValueError("A node cannot be both refined and a new occurrence")
            visible = {f["id"]: f for f in frames}
            source = visible.get(args.get("frame_id"))
            if "frame_id" in args and source is None:
                raise ValueError(
                    "Explicit memory frame_id must reference a visible original"
                )
            if source is not None and (
                source["video_time"] > cutoff
                or source.get("source_frame_id", source["id"]) != source["id"]
            ):
                raise ValueError("Use a visible original within the evidence cutoff")
            start = visible.get(args.get("start_frame_id"))
            if "start_frame_id" in args and (
                start is None
                or start["video_time"] > cutoff
                or start.get("source_frame_id", start["id"]) != start["id"]
            ):
                raise ValueError(
                    "start_frame_id needs a visible original within the evidence cutoff"
                )
            if (
                source is not None
                and start is not None
                and source["video_time"] < start["video_time"]
            ):
                raise ValueError(
                    "Visual evidence frame_id cannot precede start_frame_id"
                )
            names = set()
            for entity in args.get("entities", []):
                if entity.get("id"):
                    self._check_reference(session, entity["id"], cutoff, known_ids)
                else:
                    alias = name_key(entity["name"])
                    if alias in names:
                        raise ValueError(
                            "Give different simultaneous objects distinct per-instance names"
                        )
                    names.add(alias)
                self._entity_for(session, entity, "object", cutoff)
                if "bbox_1000" in entity:
                    if source is None:
                        raise ValueError(
                            "A memory object box needs an explicit frame_id"
                        )
                    crop_frame(source, entity["bbox_1000"])
            for key in LEVELS:
                if key in args and not args[key].strip():
                    raise ValueError("Hierarchy labels cannot be blank")
        elif kind in {"memory_retrieve", "memory_browse"}:
            for key in ("node_id", "entity_id"):
                if args.get(key):
                    self._check_reference(session, args[key], cutoff, known_ids)
            if args.get("time_range"):
                window = args["time_range"]
                if window.get("start", 0) > window.get("end", cutoff):
                    raise ValueError("Relative time interval is reversed")
            if args.get("wall_time"):
                if not self.clock["enabled"]:
                    raise ValueError(
                        "Real-time indexing is disabled; this session only has video-relative time"
                    )
                wall_window(args["wall_time"], self.clock["zone"])
            if args.get("image_query"):
                query = args["image_query"]
                source = next((f for f in frames if f["id"] == query["frame_id"]), None)
                if source is None or source["video_time"] > cutoff:
                    raise ValueError(
                        "Image query needs a visible original; inspect it first"
                    )
                crop_frame(source, query["bbox_1000"])
                if self.http is None:
                    raise ValueError(
                        "Image query requires the configured embedding model"
                    )
        else:
            super().validate_call(kind, session, args, frames, cutoff, known_ids)

    def record_storage(
        self,
        session,
        arguments,
        frames,
        cutoff,
        *,
        known_ids=None,
        operation_id=None,
        recorded_at=None,
        hierarchy_start=None,
        current_batch=False,
        defer_assignment=False,
        defer_end=False,
        review_frame_ids=None,
    ):
        """Commit semantic memory without waiting for embedding services."""
        cutoff = finite_time(cutoff)
        args = arguments
        source = next((f for f in frames if f["id"] == args.get("frame_id")), None)
        start = next((f for f in frames if f["id"] == args.get("start_frame_id")), None)
        if "frame_id" in args and source is None:
            raise ValueError(
                "Explicit memory frame_id must reference a visible original"
            )
        at = source["video_time"] if source is not None else cutoff
        # Hierarchy membership and direct visual evidence are separate. A text
        # declaration can organize this batch without acquiring any frame_id.
        hierarchy_at = (
            start["video_time"]
            if start is not None
            else cutoff
            if hierarchy_start is None
            else finite_time(hierarchy_start)
        )
        if hierarchy_at > cutoff or hierarchy_start is not None and start is not None:
            raise ValueError("Invalid harness-owned memory batch scope")
        after_frame = int(source is None and start is None and hierarchy_start is None)
        identity = [args, cutoff, at, review_frame_ids]
        # Idempotence depends on the immutable request, not mutable active state
        # used to derive its default boundary on the first execution.
        fingerprint = hashlib.sha256(packed(identity).encode()).hexdigest()
        old_receipt = (
            self.db.execute(
                "SELECT fingerprint,result FROM hm_receipts WHERE session=? AND operation_id=?",
                (session, operation_id),
            ).fetchone()
            if operation_id
            else None
        )
        if old_receipt:
            if old_receipt[0] != fingerprint:
                raise ValueError(
                    "Memory operation identity reused with different arguments"
                )
            return json.loads(old_receipt[1])
        self.validate_call(
            "memory_record", session, arguments, frames, cutoff, known_ids
        )
        marks, keys = self._marks(session, cutoff)
        old_path = self._path(
            session,
            self._at(marks, keys, hierarchy_at, current=start is None or current_batch),
            cutoff,
        )
        by_kind = {n["kind"]: n for n in old_path}
        with self.atomic():
            if source is not None:
                self.observe_frames(session, [source], cutoff, refresh=False)
            place = by_kind.get("phase", {}).get("place_id")
            if args.get("place"):
                place = self._entity_for(
                    session, {"name": args["place"]}, "place", cutoff, create=True
                )
            parent, changed, path = None, False, []
            for level in LEVELS:
                previous = by_kind.get(level)
                label = args.get(
                    level, previous["label"] if previous and not changed else None
                )
                if not isinstance(label, str) or not label.strip():
                    raise ValueError(
                        f"A new {level} needs an explicit meaningful label; no placeholder is generated"
                    )
                label = label.strip()
                validate_hierarchy_labels({name: label for name in LEVELS}, 0)
                refining = args.get("refine") == level
                if refining and changed:
                    raise ValueError(
                        "Refinement preserves the existing parent; use a separate record for a new higher-level activity"
                    )
                if refining and previous:
                    if label != previous["label"]:
                        self.db.execute(
                            "INSERT INTO hm_labels(session,node_id,label,available_at) VALUES(?,?,?,?)",
                            (session, previous["id"], label, cutoff),
                        )
                    parent = previous["id"]
                    path.append(parent)
                    continue
                replace = (
                    changed
                    or not previous
                    or name_key(label) != name_key(previous["label"])
                    or args.get("new") == level
                )
                if level == "phase" and previous and place != previous["place_id"]:
                    replace = True
                if replace:
                    parent = self._node(
                        session,
                        level,
                        parent,
                        label,
                        cutoff,
                        place if level == "phase" else None,
                    )
                    changed = True
                else:
                    parent = previous["id"]
                path.append(parent)
            if changed and source is not None and source["video_time"] < hierarchy_at:
                raise ValueError(
                    "This change starts after its visual evidence. Supply start_frame_id at the actual change, or omit frame_id for text-only memory"
                )
            if (
                changed
                or current_batch
                and self._at(marks, keys, hierarchy_at) != parent
            ):
                # Current-batch updates also supersede an older after-frame mark
                # at the same timestamp (e.g. text arrived before the first image).
                for position in (0, 1) if current_batch else (after_frame,):
                    self.db.execute(
                        "INSERT INTO hm_marks(session,boundary,after_frame,action_id,available_at) VALUES(?,?,?,?,?)",
                        (session, hierarchy_at, position, parent, cutoff),
                    )
            refs = []
            for spec in args.get("entities", []):
                ident = self._entity_for(session, spec, "object", cutoff, create=True)
                ref = {"entity_id": ident}
                if "bbox_1000" in spec:
                    cropped = crop_frame(source, spec["bbox_1000"])
                    self.db.execute(
                        "INSERT OR IGNORE INTO hm_crops VALUES(?,?,?,?,?,?)",
                        (
                            session,
                            cropped["id"],
                            source["id"],
                            ident,
                            packed(spec["bbox_1000"]),
                            cutoff,
                        ),
                    )
                    ref.update(view_id=cropped["id"], bbox_1000=spec["bbox_1000"])
                refs.append(ref)
            if source is None:
                observation_id = self._id(session, "observation")
                wall = (
                    epoch(recorded_at if recorded_at is not None else time.time())
                    if self.clock["enabled"]
                    else None
                )
                self.db.execute(
                    "INSERT INTO hm_text_observations VALUES(?,?,?,?,?,?,?,?)",
                    (
                        session,
                        observation_id,
                        parent,
                        at,
                        cutoff,
                        wall,
                        args.get("note", ""),
                        packed(refs),
                    ),
                )
            else:
                observation_id = self.db.execute(
                    "SELECT id FROM hm_frames WHERE session=? AND frame_id=?",
                    (session, source["id"]),
                ).fetchone()[0]
            if source is not None and (args.get("note") or refs):
                previous = self.db.execute(
                    "SELECT note,entities FROM hm_annotations WHERE session=? AND frame_id=? AND available_at<=? ORDER BY seq DESC LIMIT 1",
                    (session, source["id"], cutoff),
                ).fetchone()
                values = (args.get("note", ""), packed(refs))
                if not previous or tuple(previous) != values:
                    self.db.execute(
                        "INSERT INTO hm_annotations(session,frame_id,note,entities,available_at) VALUES(?,?,?,?,?)",
                        (session, source["id"], *values, cutoff),
                    )
            if args.get("end_activity") and not defer_end:
                self.db.execute(
                    "INSERT INTO hm_marks(session,boundary,after_frame,action_id,available_at) VALUES(?,?,?,?,?)",
                    (session, cutoff, 1, None, cutoff),
                )
            graph = self._snapshot(session, cutoff)
            if source is not None and not defer_assignment:
                leaf = graph["nodes"].get(observation_id)
                if leaf is None or leaf["parent"] != parent:
                    raise ValueError(
                        "frame_id evidence is outside the declared action; choose evidence within its interval or correct start_frame_id"
                    )
            if not defer_assignment:
                self._require_frame_coverage(session, cutoff, graph)
            result = {
                "recorded": True,
                "observation_id": observation_id,
                "frame_id": source["id"] if source is not None else None,
                "start_frame_id": args.get("start_frame_id"),
                "boundary_time": hierarchy_at,
                "boundary_basis": "start_frame"
                if start is not None
                else "review_start"
                if hierarchy_start is not None and hierarchy_start < cutoff
                else "recorded_at",
                "evidence_type": "frame" if source is not None else "text",
                "time_basis": "frame" if source is not None else "recorded_at",
                "video_time": at,
                "path": [
                    self._public(graph["nodes"][nid])
                    for nid in path
                    if nid in graph["nodes"]
                ],
                "entities": [
                    self._entity(session, ref["entity_id"], cutoff) for ref in refs
                ],
                "index": {"status": "pending"},
                "storage_committed": True,
            }
            # Commit the identity receipt with the tree, before awaiting a
            # service. Cancellation/restart must not duplicate a forced new
            # occurrence when the same operation is retried.
            if operation_id:
                self.db.execute(
                    "INSERT INTO hm_receipts VALUES(?,?,?,?)",
                    (session, operation_id, fingerprint, packed(result)),
                )
        return result

    def commit_turn(
        self,
        session,
        records,
        frames,
        new_frames,
        cutoff,
        capture_times=None,
        known_ids=None,
        *,
        recorded_at=None,
        unanchored_at_cutoff=False,
    ):
        """Apply observed-batch context before assigning archived frames to it."""
        with self.atomic():
            self.observe_frames(
                session,
                new_frames,
                cutoff,
                capture_times,
                refresh=False,
            )
            visible = {f["id"]: f for f in frames}
            new_ids = {f["id"] for f in new_frames}
            batch_start = min((f["video_time"] for f in new_frames), default=None)
            unanchored_records = [
                i for i, (args, _) in enumerate(records) if "start_frame_id" not in args
            ]
            structural = {*LEVELS, "place", "new", "refine"}
            context_record = (
                next(
                    (
                        i
                        for i in unanchored_records
                        if structural.intersection(records[i][0])
                    ),
                    unanchored_records[0]
                    if unanchored_records and len(unanchored_records) == len(records)
                    else None,
                )
                if new_frames
                else None
            )
            # Evidence frame_id never controls time. The first declaration can
            # initialize the review window; later unanchored changes use cutoff.
            context_start = batch_start
            if (
                unanchored_at_cutoff
                and self.recording_state(session, cutoff)["activity"]
            ):
                context_start = cutoff

            context_ends = context_record is not None and records[context_record][
                0
            ].get("end_activity", False)
            end_pending = context_ends and not (
                records[context_record][1]
                and self.db.execute(
                    "SELECT 1 FROM hm_receipts WHERE session=? AND operation_id=?",
                    (session, records[context_record][1]),
                ).fetchone()
            )

            def position(item):
                if item[0] == context_record:
                    return context_start, 0
                args = item[1][0]
                start = visible.get(args.get("start_frame_id"))
                return (start["video_time"], 1) if start is not None else (cutoff, 2)

            results = [None] * len(records)

            other_ends = [
                i
                for i, (args, operation_id) in enumerate(records)
                if i != context_record
                and args.get("end_activity")
                and not (
                    operation_id
                    and self.db.execute(
                        "SELECT 1 FROM hm_receipts WHERE session=? AND operation_id=?",
                        (session, operation_id),
                    ).fetchone()
                )
            ]

            def close_named_activity(index):
                result = results[index]
                marks, keys = self._marks(session, cutoff)
                current = self._path(
                    session, self._at(marks, keys, cutoff, current=True), cutoff
                )
                # A later activity has already closed this one. Never close the
                # new activity merely because an earlier record also said end.
                if (
                    current
                    and result["path"]
                    and current[0]["id"] == result["path"][0]["id"]
                ):
                    self.db.execute(
                        "INSERT INTO hm_marks(session,boundary,after_frame,action_id,available_at) VALUES(?,?,?,?,?)",
                        (session, cutoff, 1, None, cutoff),
                    )
                graph = self._snapshot(session, cutoff)
                result["path"] = [
                    self._public(graph["nodes"][n["id"]])
                    for n in result["path"]
                    if n["id"] in graph["nodes"]
                ]
                operation_id = records[index][1]
                if operation_id:
                    self.db.execute(
                        "UPDATE hm_receipts SET result=? WHERE session=? AND operation_id=?",
                        (packed(result), session, operation_id),
                    )

            def close_batch_context():
                nonlocal end_pending
                if not end_pending:
                    return
                # This declaration describes the batch, but its end applies
                # after the last frame, before subsequent text-only updates.
                close_named_activity(context_record)
                end_pending = False

            # Only start_frame_id supplies an explicit boundary. Independent
            # frame_id evidence can select a later, clearer image in the event.
            for index, (arguments, operation_id) in sorted(
                enumerate(records), key=position
            ):
                if index != context_record and "start_frame_id" not in arguments:
                    close_batch_context()
                results[index] = self.record_storage(
                    session,
                    arguments,
                    frames,
                    cutoff,
                    known_ids=known_ids,
                    operation_id=operation_id,
                    recorded_at=recorded_at,
                    hierarchy_start=context_start if index == context_record else None,
                    current_batch=index == context_record
                    or arguments.get("start_frame_id") in new_ids,
                    defer_assignment=True,
                    defer_end=bool(arguments.get("end_activity")),
                    review_frame_ids=[
                        f["id"]
                        for f in sorted(
                            new_frames, key=lambda f: (f["video_time"], f["id"])
                        )
                    ],
                )
            close_batch_context()
            for index in other_ends:
                close_named_activity(index)
            graph = self._snapshot(session, cutoff)
            # Semantic review is atomic: every reviewed frame must have a valid
            # path before receipts, scheduler cursors, replies or tasks advance.
            self._require_frame_coverage(session, cutoff, graph)
            for result in results:
                if result.get("frame_id"):
                    leaf = graph["nodes"].get(result["observation_id"])
                    if (
                        not result["path"]
                        or leaf is None
                        or leaf["parent"] != result["path"][-1]["id"]
                    ):
                        raise ValueError(
                            "frame_id evidence is outside this record's final action interval; choose another evidence frame or correct start_frame_id"
                        )
            if self.db.execute("SELECT 1 FROM hm_vectors LIMIT 1").fetchone():
                self.refresh_indexes(session, cutoff)
            return results

    def _require_frame_coverage(self, session, cutoff, graph):
        leaves = {
            node["frame_ids"][0]: node
            for node in graph["nodes"].values()
            if node.get("evidence_type") == "frame"
        }
        valid_paths, missing = {}, []
        for row in self.db.execute(
            "SELECT frame_id,ts FROM hm_frames WHERE session=? AND ts<=? AND available_at<=? ORDER BY ts,frame_id",
            (session, cutoff, cutoff),
        ):
            leaf = leaves.get(row["frame_id"])
            action = leaf.get("parent") if leaf else None
            if action and action not in valid_paths:
                labels, ident = {}, action
                while ident:
                    node = graph["nodes"][ident]
                    labels[node["kind"]] = node["label"]
                    ident = node.get("parent")
                try:
                    validate_hierarchy_labels(labels, 0)
                    valid_paths[action] = True
                except ValueError:
                    valid_paths[action] = False
            if not action or not valid_paths.get(action):
                missing.append(dict(row))
        if missing:
            raise MemoryCoverageError(missing)

    async def record(
        self,
        session,
        arguments,
        frames,
        cutoff,
        *,
        known_ids=None,
        operation_id=None,
        recorded_at=None,
    ):
        async with self.lock:
            result = self.record_storage(
                session,
                arguments,
                frames,
                cutoff,
                known_ids=known_ids,
                operation_id=operation_id,
                recorded_at=recorded_at,
            )
            if result.get("index", {}).get("status") == "pending":
                result["index"] = await self.index_pending(session, cutoff)
                if operation_id:
                    with self.atomic():
                        self.db.execute(
                            "UPDATE hm_receipts SET result=? WHERE session=? AND operation_id=?",
                            (packed(result), session, operation_id),
                        )
            return result

    async def finish_index(self, session, cutoff, operation_id):
        """Background indexing of a receipt already committed by the foreground."""
        cutoff = finite_time(cutoff)
        async with self.lock:
            row = self.db.execute(
                "SELECT result FROM hm_receipts WHERE session=? AND operation_id=?",
                (session, operation_id),
            ).fetchone()
            if row is None:
                raise ValueError(
                    "Cannot index a memory record that has not been committed"
                )
            result = json.loads(row[0])
            if result.get("index", {}).get("status") == "pending":
                result["index"] = await self.index_pending(session, cutoff)
                with self.atomic():
                    self.db.execute(
                        "UPDATE hm_receipts SET result=? WHERE session=? AND operation_id=?",
                        (packed(result), session, operation_id),
                    )
            return result

    def _snapshot(self, session, cutoff, filters=None, *, vectors=False,
                  exclude_frame_ids=(), exclude_observation_ids=()):
        """Build a prefix-only view of frame and independently recorded text leaves."""
        args = filters or {}
        conditions = ["session=?", "ts<=?", "available_at<=?"]
        params = [session, cutoff, cutoff]
        if exclude_observation_ids:
            identifiers = list(exclude_observation_ids)
            conditions.append("id NOT IN (" + ",".join("?" for _ in identifiers) + ")")
            params.extend(identifiers)
        window = args.get("time_range", {})
        for key, operator in [("start", ">="), ("end", "<=")]:
            if key in window:
                conditions.append("ts" + operator + "?")
                params.append(window[key])
        if args.get("wall_time"):
            start, end = wall_window(args["wall_time"], self.clock["zone"])
            conditions += ["captured_at>=?", "captured_at<?"]
            params += [start, end]
        table = (
            "hm_frames INDEXED BY hm_frames_wall"
            if args.get("wall_time")
            else "hm_frames"
        )
        frame_conditions, frame_params = list(conditions), list(params)
        if exclude_frame_ids:
            identifiers = list(exclude_frame_ids)
            frame_conditions.append("frame_id NOT IN (" + ",".join("?" for _ in identifiers) + ")")
            frame_params.extend(identifiers)
        frames = [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM "
                + table
                + " WHERE "
                + " AND ".join(frame_conditions)
                + " ORDER BY ts,id",
                frame_params,
            )
        ]
        text_table = (
            "hm_text_observations INDEXED BY hm_text_wall"
            if args.get("wall_time")
            else "hm_text_observations"
        )
        text_records = [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM "
                + text_table
                + " WHERE "
                + " AND ".join(conditions)
                + " ORDER BY ts,id",
                params,
            )
        ]
        definitions = {
            r["id"]: dict(r)
            for r in self.db.execute(
                "SELECT * FROM hm_nodes WHERE session=? AND available_at<=?",
                (session, cutoff),
            )
        }
        for row in self.db.execute(
            "SELECT node_id,label FROM hm_labels WHERE session=? AND available_at<=? ORDER BY available_at,seq",
            (session, cutoff),
        ):
            if row["node_id"] in definitions:
                definitions[row["node_id"]]["label"] = row["label"]
        entities = {
            r["id"]: {
                "id": r["id"],
                "kind": r["kind"],
                "label": r["description"],
                "occurrences": [],
                "children": [],
                "time_range": None,
            }
            for r in self.db.execute(
                "SELECT * FROM ego_entities WHERE session=? AND available_at<=?",
                (session, cutoff),
            )
        }
        marks, keys = self._marks(session, cutoff)
        current = self._at(marks, keys, cutoff, current=True)
        active_path = self._path(session, current, cutoff) if current else []
        active = {n["id"] for n in active_path}
        annotations = {}
        for row in self.db.execute(
            "SELECT * FROM hm_annotations WHERE session=? AND available_at<=? ORDER BY seq",
            (session, cutoff),
        ):
            annotations.setdefault(row["frame_id"], []).append(dict(row))
        leaves = []
        for frame in frames:
            action = self._at(marks, keys, frame["ts"])
            if action is None:
                continue
            refs, notes = [], []
            for item in annotations.get(frame["frame_id"], []):
                if item["note"] and item["note"] not in notes:
                    notes.append(item["note"])
                for ref in json.loads(item["entities"]):
                    if ref not in refs:
                        refs.append(ref)
            leaf = {
                "id": frame["id"],
                "kind": "observation",
                "parent": action,
                "label": definitions[action]["label"],
                "notes": notes,
                "entities": refs,
                "frame_ids": [frame["frame_id"]],
                "children": [],
                "time_range": [frame["ts"], frame["ts"]],
                "closed": True,
                "evidence_type": "frame",
                "time_basis": "frame",
            }
            if self.clock["enabled"] and frame["captured_at"] is not None:
                leaf["wall_range"] = [frame["captured_at"], frame["captured_at"]]
            leaves.append(leaf)
        for record in text_records:
            leaf = {
                "id": record["id"],
                "kind": "observation",
                "parent": record["action_id"],
                "label": definitions[record["action_id"]]["label"],
                "notes": [record["note"]] if record["note"] else [],
                "entities": json.loads(record["entities"]),
                "frame_ids": [],
                "children": [],
                "time_range": [record["ts"], record["ts"]],
                "closed": True,
                "evidence_type": "text",
                "time_basis": "recorded_at",
            }
            if self.clock["enabled"] and record["captured_at"] is not None:
                leaf["wall_range"] = [record["captured_at"], record["captured_at"]]
            leaves.append(leaf)
        nodes = {}
        for leaf in sorted(leaves, key=lambda n: (n["time_range"][0], n["id"])):
            path, nid = [], leaf["parent"]
            while nid:
                definition = definitions[nid]
                path.append(nid)
                nodes.setdefault(
                    nid,
                    {
                        **definition,
                        "children": [],
                        "frame_ids": [],
                        "time_range": None,
                        "closed": nid not in active,
                        "notes": [],
                    },
                )
                nid = definition["parent"]
            for child, parent in zip(path, path[1:]):
                if child not in nodes[parent]["children"]:
                    nodes[parent]["children"].append(child)
            nodes[leaf["id"]] = leaf
            nodes[leaf["parent"]]["children"].append(leaf["id"])
            for node_id in path:
                node = nodes[node_id]
                node["frame_ids"].extend(leaf["frame_ids"])
                bounds = node["time_range"]
                node["time_range"] = (
                    [
                        min(bounds[0], leaf["time_range"][0]),
                        max(bounds[1], leaf["time_range"][1]),
                    ]
                    if bounds
                    else list(leaf["time_range"])
                )
                if "wall_range" in leaf:
                    bounds = node.get("wall_range")
                    node["wall_range"] = (
                        [
                            min(bounds[0], leaf["wall_range"][0]),
                            max(bounds[1], leaf["wall_range"][1]),
                        ]
                        if bounds
                        else list(leaf["wall_range"])
                    )
            place_ids = {definitions[nid].get("place_id") for nid in path} - {None}
            for ident in {r["entity_id"] for r in leaf["entities"]} | place_ids:
                entity = entities[ident]
                entity["occurrences"].append(leaf["id"])
                old = entity["time_range"]
                entity["time_range"] = (
                    [
                        min(old[0], leaf["time_range"][0]),
                        max(old[1], leaf["time_range"][1]),
                    ]
                    if old
                    else list(leaf["time_range"])
                )
        entities = {k: v for k, v in entities.items() if v["occurrences"]}
        graph = {
            "nodes": nodes,
            "entities": entities,
            "active_path": [n["id"] for n in active_path if n["id"] in nodes],
            "cutoff": cutoff,
        }
        if vectors:
            self._vectors(graph)
        return graph

    def _cache_key(self, kind, value):
        model = self.embedding["model"] if self.embedding else "none"
        return hashlib.sha256(packed([model, kind, value]).encode()).hexdigest()

    def _cache(self):
        return {
            r["key"]: json.loads(r["vector"])
            for r in self.db.execute("SELECT * FROM hm_vectors")
        }

    def _vectors(self, graph):
        cache, nodes = self._cache(), graph["nodes"]

        def text_vector(text):
            return cache.get(self._cache_key("text", text))

        for node in nodes.values():
            if node["kind"] != "observation":
                continue
            node["_text"] = pool(
                [text_vector(node["label"]), *[text_vector(n) for n in node["notes"]]]
            )
            node["_visual"] = pool(
                [
                    cache.get(self._cache_key("crop", r["view_id"]))
                    for r in node["entities"]
                    if r.get("view_id")
                ]
            )
            node["_document"] = "\n".join(
                [
                    node["label"],
                    *node["notes"],
                    *[
                        graph["entities"][r["entity_id"]]["label"]
                        for r in node["entities"]
                    ],
                ]
            )
        for kind in reversed(LEVELS):
            for node in nodes.values():
                if node["kind"] != kind:
                    continue
                children = [nodes[c] for c in node["children"]]
                place = graph["entities"].get(node.get("place_id"))
                node["_text"] = pool(
                    [
                        text_vector(node["label"]),
                        text_vector(place["label"]) if place else None,
                        *[c.get("_text") for c in children],
                    ]
                )
                node["_visual"] = pool([c.get("_visual") for c in children])
                node["_document"] = "\n".join(
                    dict.fromkeys(
                        [
                            node["label"],
                            *([place["label"]] if place else []),
                            *[c["_document"] for c in children],
                        ]
                    )
                )
        for entity in graph["entities"].values():
            views = [
                r["view_id"]
                for oid in entity["occurrences"]
                for r in nodes[oid]["entities"]
                if r["entity_id"] == entity["id"] and r.get("view_id")
            ]
            entity["_text"] = text_vector(entity["label"])
            entity["_visual"] = pool(
                [cache.get(self._cache_key("crop", v)) for v in views]
            )
            entity["_document"] = entity["label"]

    async def index_pending(self, session, cutoff):
        if self.http is None:
            return {"status": "disabled", "visual_source": "object_crops_only"}
        graph = self._snapshot(session, cutoff)
        texts = {n["label"] for n in graph["nodes"].values()} | {
            e["label"] for e in graph["entities"].values()
        }
        texts |= {text for n in graph["nodes"].values() for text in n.get("notes", [])}
        texts -= set(UNKNOWN.values())
        cache, calls = self._cache(), 0
        try:
            for value in sorted(texts):
                key = self._cache_key("text", value)
                if key not in cache:
                    vector = await self._embed([{"type": "text", "text": value}])
                    with self.atomic():
                        self.db.execute(
                            "INSERT OR REPLACE INTO hm_vectors VALUES(?,?)",
                            (key, packed(vector)),
                        )
                        self.db.execute(
                            "INSERT OR IGNORE INTO ego_meta VALUES('embedding_signature',?)",
                            (packed([self.embedding["model"], len(vector)]),),
                        )
                    cache[key] = vector
                    calls += 1
            for row in self.db.execute(
                "SELECT * FROM hm_crops WHERE session=? AND available_at<=?",
                (session, cutoff),
            ).fetchall():
                key = self._cache_key("crop", row["id"])
                if key not in cache:
                    image = crop_frame(
                        self._frame(session, row["frame_id"], cutoff),
                        json.loads(row["bbox"]),
                    )
                    vector = await self._embed(
                        [{"type": "image_url", "image_url": {"url": image["image"]}}]
                    )
                    with self.atomic():
                        self.db.execute(
                            "INSERT OR REPLACE INTO hm_vectors VALUES(?,?)",
                            (key, packed(vector)),
                        )
                    cache[key] = vector
                    calls += 1
            self.refresh_indexes(session, cutoff)
            return {
                "status": "ready",
                "embedding_calls": calls,
                "visual_source": "object_crops_only",
            }
        except Exception as exc:
            # Preserve successful storage. A transport failure must not conceal
            # that side effect or make a retry create a second tree occurrence.
            return {
                "status": "pending",
                "error": f"{type(exc).__name__}: {exc}",
                "storage_committed": True,
                "visual_source": "object_crops_only",
            }

    def refresh_indexes(self, session, cutoff):
        graph = self._snapshot(session, cutoff, vectors=True)
        with self.atomic():
            for node in [*graph["nodes"].values(), *graph["entities"].values()]:
                keys = []
                for kind in ("_text", "_visual"):
                    vector = node.get(kind)
                    key = self._cache_key("pooled", vector) if vector else None
                    if vector:
                        self.db.execute(
                            "INSERT OR IGNORE INTO hm_vectors VALUES(?,?)",
                            (key, packed(vector)),
                        )
                    keys.append(key)
                previous = self.db.execute(
                    "SELECT text_key,visual_key FROM hm_node_vectors WHERE session=? AND node_id=? AND available_at<=? ORDER BY available_at DESC,seq DESC LIMIT 1",
                    (session, node["id"], cutoff),
                ).fetchone()
                if previous is None or tuple(previous) != tuple(keys):
                    self.db.execute(
                        "INSERT INTO hm_node_vectors(session,node_id,available_at,text_key,visual_key) VALUES(?,?,?,?,?)",
                        (session, node["id"], cutoff, *keys),
                    )

    def _public(self, node):
        result = {
            k: copy.deepcopy(node[k])
            for k in (
                "id",
                "kind",
                "label",
                "time_range",
                "closed",
                "parent",
                "frame_ids",
                "notes",
                "entities",
                "place_id",
                "evidence_type",
                "time_basis",
            )
            if k in node and node[k] not in (None, [])
        }
        result["child_count"] = len(node.get("children", []))
        if node.get("kind") == "observation":
            result["frame_ids"] = list(node.get("frame_ids", []))
        else:
            result.pop("frame_ids", None)
        if node.get("occurrences"):
            result["occurrence_count"] = len(node["occurrences"])
        if self.clock["enabled"] and self.clock["inject"] and node.get("wall_range"):
            result["wall_time"] = [
                iso(t, self.clock["zone"]) for t in node["wall_range"]
            ]
        return result

    def _context(self, graph, node, child_limit=6):
        result = self._public(node)
        ancestors, parent = [], node.get("parent")
        while parent:
            record = graph["nodes"][parent]
            ancestors.append(self._public(record))
            parent = record.get("parent")
        result["ancestors"] = list(reversed(ancestors))
        result["children"] = [
            self._public(graph["nodes"][nid])
            for nid in node.get("children", [])[:child_limit]
        ]
        if node.get("occurrences"):
            result["occurrences"] = (
                [
                    self._context(graph, graph["nodes"][nid], 0)
                    for nid in node["occurrences"][-child_limit:]
                ]
                if child_limit
                else []
            )
        return result

    def recording_state(self, session, cutoff):
        """Current committed writing position, independent of historical catalogs.

        These components continue until a memory record changes or closes them.
        Objects/notes annotate observations and have no persistent active
        state; do not turn previously observed entities into current objects.
        """
        cutoff = finite_time(cutoff)
        marks, keys = self._marks(session, cutoff)
        current = self._at(marks, keys, cutoff, current=True)
        path = self._path(session, current, cutoff) if current else []
        state = dict.fromkeys((*LEVELS, "place"))
        for node in path:
            state[node["kind"]] = {"id": node["id"], "label": node["label"]}
            if node.get("place_id"):
                entity = self.db.execute(
                    "SELECT id,description FROM ego_entities WHERE session=? AND id=? AND available_at<=?",
                    (session, node["place_id"], cutoff),
                ).fetchone()
                if entity is None:
                    raise ValueError("Missing or future active place")
                state["place"] = {
                    "id": entity["id"],
                    "label": entity["description"],
                }
        return state

    def catalog(self, session, cutoff):
        graph = self._snapshot(session, cutoff)
        roots = sorted(
            (n for n in graph["nodes"].values() if n["kind"] == "activity"),
            key=lambda n: n["time_range"][0],
        )
        entities = sorted(graph["entities"].values(), key=lambda e: e["time_range"][1])
        result = {
            "activities": [self._public(n) for n in roots[-32:]],
            "active_path": [
                self._public(graph["nodes"][nid]) for nid in graph["active_path"]
            ],
            "entities": [
                {"id": e["id"], "kind": e["kind"], "description": e["label"]}
                for e in entities[-32:]
            ],
            "activity_count": len(roots),
            "entity_count": len(entities),
            "truncated": len(roots) > 32 or len(entities) > 32,
        }
        return result

    @staticmethod
    def _read_cutoff(cutoff, archive_cutoff):
        if archive_cutoff is _ALL_HISTORY:
            return cutoff
        return min(cutoff, finite_time(archive_cutoff)) if archive_cutoff is not None else None

    @staticmethod
    def _read_visibility(observed_cutoff, read_cutoff):
        return {
            "visibility": "archived_context_only",
            "archive_cutoff": read_cutoff,
            "observation_cutoff": observed_cutoff,
            "instruction": "Use retained conversation images first. Memory tools expose only history retired at a context rotation; current-window memories are unavailable.",
        }

    async def browse(self, session, arguments, cutoff, *, known_ids=None,
                     archive_cutoff=_ALL_HISTORY, exclude_frame_ids=(),
                     exclude_observation_ids=()):
        self.validate_call("memory_browse", session, arguments, [], cutoff, known_ids)
        observed_cutoff = cutoff
        cutoff = self._read_cutoff(cutoff, archive_cutoff)
        visibility = self._read_visibility(observed_cutoff, cutoff) if archive_cutoff is not _ALL_HISTORY else {}
        if cutoff is None:
            return {"nodes": [], "total": 0, "scope": "archived_history", **visibility}
        graph = self._snapshot(session, cutoff, arguments,
                               exclude_frame_ids=exclude_frame_ids,
                               exclude_observation_ids=exclude_observation_ids)
        ident = arguments.get("node_id")
        node = graph["nodes"].get(ident) or graph["entities"].get(ident)
        if ident and node is None:
            return {
                "nodes": [],
                "total": 0,
                "cutoff": cutoff,
                "scope": "requested_time_window",
                **visibility,
            }
        if node:
            ids = node.get("occurrences", node.get("children", []))
            candidates = [graph["nodes"][nid] for nid in ids]
        else:
            level = arguments.get("level", "activity")
            candidates = (
                list(graph["entities"].values())
                if level == "entity"
                else [n for n in graph["nodes"].values() if n["kind"] == level]
            )
        candidates.sort(key=lambda n: (n["time_range"][0], n["id"]))
        offset, limit = arguments.get("offset", 0), arguments.get("limit", 16)
        end = min(offset + limit, len(candidates))
        result = {
            "nodes": [self._context(graph, n) for n in candidates[offset:end]],
            "total": len(candidates),
            "offset": offset,
            "next_offset": end if end < len(candidates) else None,
            "cutoff": cutoff,
            "scope": "requested_time_window"
            if arguments.get("time_range") or arguments.get("wall_time")
            else "visible_history",
            **visibility,
        }
        if node:
            result["node"] = self._context(graph, node, 0)
        return result

    async def search(
        self,
        session_id,
        *,
        cutoff,
        arguments,
        frames=(),
        known_ids=None,
        image_budget=None,
        archive_cutoff=_ALL_HISTORY,
        exclude_frame_ids=(),
        exclude_observation_ids=(),
    ):
        args, session = arguments, session_id
        self.validate_call("memory_retrieve", session, args, frames, cutoff, known_ids)
        observed_cutoff = cutoff
        cutoff = self._read_cutoff(cutoff, archive_cutoff)
        visibility = self._read_visibility(observed_cutoff, cutoff) if archive_cutoff is not _ALL_HISTORY else {}
        if cutoff is None:
            return {"nodes": [], "frames": [], "evidence_frame_ids": [],
                    "coverage": "no_archived_history", "total_matches": 0,
                    "scope": "archived_history", **visibility}
        graph = self._snapshot(session, cutoff, args, vectors=True,
                               exclude_frame_ids=exclude_frame_ids,
                               exclude_observation_ids=exclude_observation_ids)
        nodes, entities = graph["nodes"], graph["entities"]
        query_vector, image_vector = None, None
        if args.get("query") and self.http:
            query_vector = await self._embed(
                [{"type": "text", "text": args["query"]}], query=True
            )
        if args.get("image_query"):
            ref = args["image_query"]
            source = next(f for f in frames if f["id"] == ref["frame_id"])
            crop = crop_frame(source, ref["bbox_1000"])
            image_vector = await self._embed(
                [{"type": "image_url", "image_url": {"url": crop["image"]}}], query=True
            )
        scopes = None
        if args.get("node_id"):
            root = args["node_id"]
            scopes = set()
            pending = [root]
            while pending:
                ident = pending.pop()
                if ident not in nodes or ident in scopes:
                    continue
                scopes.add(ident)
                pending.extend(nodes[ident]["children"])
        if args.get("entity_id"):
            entity = entities.get(args["entity_id"])
            ids = set(entity["occurrences"]) if entity else set()
            for ident in list(ids):
                parent = nodes[ident].get("parent")
                while parent:
                    ids.add(parent)
                    parent = nodes[parent].get("parent")
            ids.add(args["entity_id"])
            scopes = ids if scopes is None else scopes & ids
        semantic = bool(args.get("query") or args.get("image_query"))
        levels = (
            {args["level"]}
            if args.get("level")
            else (
                {"activity", "phase", "action", "entity", "observation"}
                if args.get("image_query")
                else {"activity", "phase", "action", "entity"}
                if semantic
                else {"activity"}
            )
        )
        candidates = [
            n
            for n in nodes.values()
            if (
                n["kind"] in levels
                or (
                    semantic
                    and not args.get("level")
                    and n.get("evidence_type") == "text"
                )
            )
            and (scopes is None or n["id"] in scopes)
        ]
        if "entity" in levels:
            candidates += [
                e for e in entities.values() if scopes is None or e["id"] in scopes
            ]
        scores = {n["id"]: 0.0 for n in candidates}
        sources = {n["id"]: [] for n in candidates}

        def ranking(values, source):
            ordered = sorted(
                ((nid, score) for nid, score in values if score > 0),
                key=lambda p: (-p[1], p[0]),
            )
            for rank, (nid, _) in enumerate(
                ordered[: max(48, args.get("limit", 8) * 4)], 1
            ):
                scores[nid] += 1 / (60 + rank)
                sources[nid].append(source)

        words = terms(args.get("query", ""))
        if words:
            ranking(
                [
                    (n["id"], len(words & terms(n["_document"])) / len(words))
                    for n in candidates
                ],
                "text_lexical",
            )
        if query_vector:
            ranking(
                [(n["id"], dot(query_vector, n.get("_text"))) for n in candidates],
                "hierarchical_text_vector",
            )
        visual_query = image_vector or query_vector
        if visual_query:
            ranking(
                [(n["id"], dot(visual_query, n.get("_visual"))) for n in candidates],
                "descendant_crop_vector",
            )
        selected = [n for n in candidates if not semantic or scores[n["id"]] > 0]
        order = args.get("order", "relevance")
        selected.sort(
            key=(lambda n: (n["time_range"][0], n["id"]))
            if order == "earliest"
            else (lambda n: (-n["time_range"][1], n["id"]))
            if order == "latest"
            else (lambda n: (-scores[n["id"]], n["time_range"][0], n["id"]))
        )
        total = len(selected)
        selected = selected[: args.get("limit", 8)]
        hits = []
        evidence = []
        for node in selected:
            hit = self._context(graph, node)
            hit.update(
                score=scores[node["id"]],
                match_sources=sources[node["id"]] or ["time_or_structure_filter"],
            )
            hits.append(hit)
            leaf_ids = node.get("occurrences") or [
                n["id"]
                for n in nodes.values()
                if n["kind"] == "observation"
                and n["frame_ids"]
                and n["frame_ids"][0] in node.get("frame_ids", [])
            ]
            if node["kind"] == "observation":
                leaf_ids = [node["id"]]
            if args.get("entity_id"):
                occurrences = set(
                    entities.get(args["entity_id"], {}).get("occurrences", [])
                )
                leaf_ids = [ident for ident in leaf_ids if ident in occurrences]
            leaf_ids.sort(
                key=lambda ident: -(
                    dot(visual_query, nodes[ident].get("_visual"))
                    + dot(query_vector, nodes[ident].get("_text"))
                    + len(words & terms(nodes[ident]["_document"]))
                )
            )
            for ident in leaf_ids:
                for fid in nodes[ident]["frame_ids"]:
                    if fid not in evidence:
                        evidence.append(fid)
        budget = min(self.k, image_budget if image_budget is not None else self.k)
        attached = (
            [self._frame(session, fid, cutoff) for fid in evidence[:budget]]
            if args.get("include_images", True)
            else []
        )
        return {
            "nodes": hits,
            "frames": attached,
            "evidence_frame_ids": evidence,
            "cutoff": cutoff,
            "coverage": "ranked_candidates" if semantic else "filtered_nodes",
            "total_matches": None if semantic else total,
            "truncated": total > len(selected),
            "images_truncated": bool(
                args.get("include_images", True) and len(evidence) > budget
            ),
            "visual_index_source": "object_crops_only",
            "hierarchy": "activity/phase/action/observation",
            "scope": "requested_time_window"
            if args.get("time_range") or args.get("wall_time")
            else "visible_history",
            **visibility,
        }

    async def inspect(self, session_id, arguments, cutoff, *, frames=(),
                      known_ids=None, image_budget=None, archive_cutoff=_ALL_HISTORY,
                      exclude_frame_ids=(), exclude_observation_ids=()):
        if archive_cutoff is _ALL_HISTORY and not exclude_frame_ids:
            return await super().inspect(session_id, arguments, cutoff, frames=frames,
                                         known_ids=known_ids, image_budget=image_budget)
        self.validate_call("memory_inspect", session_id, arguments, frames, cutoff, known_ids)
        read_cutoff = self._read_cutoff(cutoff, archive_cutoff)
        selected, unavailable, already_visible = {}, [], []
        visible_ids = set(exclude_frame_ids)
        for fid in arguments["frame_ids"]:
            if fid in visible_ids:
                already_visible.append(fid)
                continue
            try:
                # Never satisfy an archive read from current visible frames.
                if read_cutoff is None:
                    raise ValueError("No retired context yet")
                original = self._frame(session_id, fid, read_cutoff)
                selected[original["id"]] = original
            except ValueError:
                unavailable.append(fid)
        budget = min(self.k, image_budget if image_budget is not None else self.k)
        result = {
            "frames": list(selected.values())[:budget],
            "requested_views": [{k: v for k, v in f.items() if k != "image"}
                                for f in selected.values()],
            "not_archived_frame_ids": unavailable,
            "images_truncated": len(selected) > budget,
            "scope": "archived_history",
            **self._read_visibility(cutoff, read_cutoff),
        }
        if already_visible:
            result["already_visible_frame_ids"] = already_visible
        return result

"""Evidence identity must not invent event boundaries or placeholder hierarchy."""

import tempfile
import unittest
from pathlib import Path

from streaming_agent.agent_protocol import ContractError, validate
from streaming_agent.hierarchical_memory import HierarchicalMemory, MemoryCoverageError
from .fixtures_egocentric_memory import scene


def record(**changes):
    return {
        "activity": "Preparing food",
        "phase": "Preparation",
        "action": "Washing cups",
        "note": "SCRIPTED washing cups",
        **changes,
    }


class NoPlaceholderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = HierarchicalMemory(Path(self.temp.name) / "memory")

    async def asyncTearDown(self):
        await self.store.close()
        self.temp.cleanup()

    def commit(self, start, end, records, key="turn", prior=()):
        frames = [scene(t) for t in range(start, end + 1)]
        return self.store.commit_turn(
            "s",
            [(r, f"{key}-{i}") for i, r in enumerate(records)],
            [*prior, *frames],
            frames,
            end,
            unanchored_at_cutoff=True,
        )

    def assert_no_placeholders(self):
        self.assertEqual(
            self.store.db.execute(
                "SELECT count(*) FROM hm_nodes WHERE label LIKE 'Unclassified %'"
            ).fetchone()[0],
            0,
        )

    def paths(self, cutoff):
        g = self.store._snapshot("s", cutoff)
        return {
            n["frame_ids"][0]: g["nodes"][n["parent"]]["label"]
            for n in g["nodes"].values()
            if n.get("evidence_type") == "frame"
        }

    async def test_frame_archive_without_semantics_has_no_nodes_or_vectors(self):
        self.store.observe_frames(
            "s", [scene(t) for t in range(8)], 7, include_hierarchy=False
        )
        self.store.refresh_indexes("s", 7)
        g = self.store._snapshot("s", 7)
        self.assertEqual(g["nodes"], {})
        self.assertNotIn("unassigned_frames", g)
        for table in ("hm_nodes", "hm_vectors", "hm_node_vectors"):
            self.assertEqual(
                self.store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
            )
        result = await self.store.browse("s", {}, 7)
        self.assertEqual(result["nodes"], [])
        self.assertNotIn("unassigned_frames", result)
        images = await self.store.inspect("s", {"frame_ids": ["f0", "f7"]}, 7)
        self.assertEqual([f["id"] for f in images["frames"]], ["f0", "f7"])

    async def test_late_evidence_does_not_move_initial_interval_start(self):
        args = record(
            frame_id="f7", entities=[{"name": "cup", "bbox_1000": [0, 0, 500, 1000]}]
        )
        receipt = self.commit(0, 7, [args])[0]
        self.assert_no_placeholders()
        self.assertEqual(receipt["boundary_time"], 0)
        self.assertIsNone(receipt["start_frame_id"])
        self.assertEqual(receipt["frame_id"], "f7")
        self.assertEqual(self.paths(7), {f"f{i}": "Washing cups" for i in range(8)})
        self.assertEqual(
            self.store.db.execute("SELECT frame_id FROM hm_crops").fetchone()[0], "f7"
        )
        annotated = {
            r[0] for r in self.store.db.execute("SELECT frame_id FROM hm_annotations")
        }
        self.assertEqual(annotated, {"f7"})

    async def test_late_initial_start_is_rejected_while_originals_remain_pending(self):
        self.store.observe_frames(
            "s", [scene(t) for t in range(8)], 7, include_hierarchy=False
        )
        with self.assertRaises(MemoryCoverageError) as caught:
            self.commit(0, 7, [record(start_frame_id="f5", frame_id="f7")])
        self.assert_no_placeholders()
        self.assertEqual(
            [r["frame_id"] for r in caught.exception.issues[0]["uncovered_frames"]],
            [f"f{i}" for i in range(5)],
        )
        for table in ("hm_frames", "hm_nodes", "hm_receipts", "hm_node_vectors"):
            self.assertEqual(
                self.store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
            )
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM frames").fetchone()[0], 8
        )
        self.commit(
            0,
            7,
            [
                record(
                    action="Inspecting cups", note="SCRIPTED inspecting before washing"
                ),
                record(start_frame_id="f5", frame_id="f7"),
            ],
        )
        self.assertEqual(
            [self.paths(7)[f"f{i}"] for i in range(8)],
            ["Inspecting cups"] * 5 + ["Washing cups"] * 3,
        )

    async def test_multiple_events_use_boundaries_separately_from_clear_evidence(self):
        self.commit(
            0,
            7,
            [
                record(start_frame_id="f0", frame_id="f3"),
                record(
                    start_frame_id="f4",
                    frame_id="f7",
                    action="Drying cups",
                    note="SCRIPTED drying",
                ),
            ],
        )
        self.assert_no_placeholders()
        self.assertEqual(
            [self.paths(7)[f"f{i}"] for i in range(8)],
            ["Washing cups"] * 4 + ["Drying cups"] * 4,
        )

    async def test_text_boundary_never_attaches_an_image(self):
        self.commit(0, 7, [record()], key="initial")
        receipt = self.commit(
            8, 15, [record(start_frame_id="f11", action="Drying cups")], key="next"
        )[0]
        self.assert_no_placeholders()
        self.assertIsNone(receipt["frame_id"])
        self.assertEqual(receipt["start_frame_id"], "f11")
        self.assertEqual(receipt["boundary_time"], 11)
        leaf = self.store._snapshot("s", 15)["nodes"][receipt["observation_id"]]
        self.assertEqual(leaf["frame_ids"], [])
        self.assertEqual(leaf["time_basis"], "recorded_at")
        self.assertEqual(leaf["time_range"], [15, 15])
        self.assertEqual(len(self.paths(15)), 16)

    async def test_evidence_without_a_change_boundary_does_not_backdate_change(self):
        self.commit(0, 7, [record()], key="first")
        self.commit(
            8,
            15,
            [record(frame_id="f15", action="Drying cups")],
            key="next",
            prior=[scene(i) for i in range(8)],
        )
        self.assertEqual(
            [self.paths(15)[f"f{i}"] for i in range(8, 16)],
            ["Washing cups"] * 7 + ["Drying cups"],
        )
        self.assert_no_placeholders()

    async def test_changed_state_with_earlier_evidence_requires_explicit_start(self):
        self.commit(0, 7, [record()], key="first")
        with self.assertRaisesRegex(ValueError, "start_frame_id"):
            self.commit(
                8, 15, [record(frame_id="f12", action="Drying cups")], key="bad"
            )
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM hm_frames").fetchone()[0], 8
        )
        self.commit(
            8,
            15,
            [record(start_frame_id="f10", frame_id="f12", action="Drying cups")],
            key="correct",
        )
        self.assertEqual(
            [self.paths(15)[f"f{i}"] for i in range(8, 16)],
            ["Washing cups"] * 2 + ["Drying cups"] * 6,
        )

    async def test_evidence_from_another_event_rolls_back_the_whole_update(self):
        with self.assertRaisesRegex(ValueError, "final action interval"):
            self.commit(
                0,
                7,
                [
                    record(start_frame_id="f0", frame_id="f7"),
                    record(start_frame_id="f4", frame_id="f5", action="Drying cups"),
                ],
            )
        for table in (
            "hm_nodes",
            "hm_frames",
            "hm_receipts",
            "hm_counters",
            "hm_annotations",
        ):
            self.assertEqual(
                self.store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
            )

    async def test_after_ended_activity_next_review_requires_complete_initialization(
        self,
    ):
        self.commit(0, 7, [record(frame_id="f2", end_activity=True)])
        self.assertTrue(
            all(v is None for v in self.store.recording_state("s", 7).values())
        )
        self.store.observe_frames("s", [scene(8), scene(9)], 9, include_hierarchy=False)
        with self.assertRaises(MemoryCoverageError):
            self.commit(8, 9, [], key="empty")
        self.assert_no_placeholders()
        self.assertNotIn("unassigned_frames", self.store.catalog("s", 9))
        self.assertEqual(len(self.paths(9)), 8)
        self.commit(
            8,
            9,
            [
                record(
                    activity="Cleaning up",
                    phase="Cleanup",
                    action="Rinsing the counter",
                )
            ],
            key="restart",
        )
        self.assertEqual(len(self.paths(9)), 10)

    async def test_partial_initial_labels_are_rejected_without_synthetic_defaults(self):
        for args in (
            {"note": "SCRIPTED note"},
            record(activity="Unclassified activity"),
        ):
            with self.assertRaises(ValueError):
                self.commit(0, 7, [args])
        self.assert_no_placeholders()
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM hm_nodes").fetchone()[0], 0
        )

    async def test_ending_previous_activity_does_not_close_a_later_activity(self):
        self.commit(
            0,
            7,
            [
                record(start_frame_id="f0", frame_id="f2", end_activity=True),
                record(
                    start_frame_id="f4",
                    frame_id="f6",
                    activity="Cleaning dishes",
                    phase="Cleanup",
                    action="Rinsing plates",
                ),
            ],
        )
        self.assertEqual(
            self.store.recording_state("s", 7)["activity"]["label"], "Cleaning dishes"
        )
        self.assertEqual(
            [self.paths(7)[f"f{i}"] for i in range(8)],
            ["Washing cups"] * 4 + ["Rinsing plates"] * 4,
        )
        self.assert_no_placeholders()

    async def test_repeat_initial_update_remains_idempotent_after_state_changes(self):
        args = [record(frame_id="f7", end_activity=True)]
        first = self.commit(0, 7, args)
        before = {
            t: list(self.store.db.execute(f"SELECT * FROM {t}"))
            for t in ("hm_nodes", "hm_frames", "hm_marks", "hm_receipts")
        }
        again = self.commit(0, 7, args)
        self.assertEqual(first, again)
        for t, rows in before.items():
            self.assertEqual(rows, list(self.store.db.execute(f"SELECT * FROM {t}")))

    async def test_boundary_is_visible_original_and_does_not_satisfy_bbox_evidence(
        self,
    ):
        validate({"memory": [record(start_frame_id="f0")]}, require_memory=True)
        with self.assertRaises(ContractError):
            validate(
                {
                    "memory": [
                        record(
                            start_frame_id="f0",
                            entities=[{"name": "cup", "bbox_1000": [0, 0, 500, 1000]}],
                        )
                    ]
                },
                require_memory=True,
            )
        for start in ("missing", "f99"):
            with self.assertRaisesRegex(ValueError, "start_frame_id"):
                self.commit(0, 7, [record(start_frame_id=start)])
        with self.assertRaisesRegex(ValueError, "precede"):
            self.commit(0, 7, [record(start_frame_id="f5", frame_id="f2")])
        self.assert_no_placeholders()

"""A batch's declared context owns its frames without forging text evidence."""

import json
import copy
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.hierarchical_memory import HierarchicalMemory, UNKNOWN
from .fixtures_egocentric_memory import scene


class BatchMemoryScopeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = HierarchicalMemory(Path(self.temp.name))

    async def asyncTearDown(self):
        await self.store.close()
        self.temp.cleanup()

    def commit(self, start, end, records, *, key="turn", prior_frames=()):
        records = copy.deepcopy(records)
        for record in records:
            if "activity" in record:
                record.setdefault("phase", "Preparation")
                record.setdefault("action", "Mixing")
            if "frame_id" in record:
                record.setdefault("start_frame_id", record["frame_id"])
        frames = [scene(t) for t in range(start, end + 1)]
        return self.store.commit_turn(
            "s",
            [(r, f"{key}-{i}") for i, r in enumerate(records)],
            [*prior_frames, *frames],
            frames,
            end,
        )

    def paths(self, cutoff):
        graph = self.store._snapshot("s", cutoff)
        result = {}
        for node in graph["nodes"].values():
            if node.get("evidence_type") != "frame":
                continue
            path = []
            parent = node["parent"]
            while parent:
                value = graph["nodes"][parent]
                path.append((value["id"], value["label"]))
                parent = value["parent"]
            result[node["frame_ids"][0]] = list(reversed(path))
        return result

    async def test_first_named_batch_has_no_placeholder_and_text_has_no_image(self):
        args = dict(
            activity="Cooking",
            phase="Preparation",
            action="Mixing",
            note="Stirring batter.",
        )
        result = self.commit(0, 7, [args])[0]
        graph = self.store._snapshot("s", 7)
        self.assertFalse(
            any(n["label"] in UNKNOWN.values() for n in graph["nodes"].values())
        )
        self.assertEqual(len(self.paths(7)), 8)
        for path in self.paths(7).values():
            self.assertEqual(
                [label for _, label in path], ["Cooking", "Preparation", "Mixing"]
            )
        leaf = graph["nodes"][result["observation_id"]]
        self.assertEqual(leaf["frame_ids"], [])
        self.assertEqual(leaf["time_range"], [7, 7])
        self.assertEqual(leaf["time_basis"], "recorded_at")
        self.assertIsNone(result["frame_id"])
        self.assertNotIn("frame_id", args)
        self.assertEqual(self.store.catalog("s", 6)["activity_count"], 0)

    async def test_single_frame_at_zero_belongs_to_declared_activity(self):
        self.commit(0, 0, [dict(activity="Decorating", note="Holding a notebook.")])
        self.assertEqual(self.paths(0)["f0"][0][1], "Decorating")
        self.assertEqual(self.store.catalog("s", 0)["activity_count"], 1)

    async def test_next_batch_switch_preserves_history_and_reuses_unchanged_ids(self):
        self.commit(
            0, 7, [dict(activity="Cooking", action="Mixing", note="Mixing batter.")]
        )
        first = self.paths(7)
        self.commit(
            8,
            15,
            [dict(activity="Cleaning", action="Washing", note="Cleaning the bowl.")],
            key="next",
        )
        current = self.paths(15)
        self.assertEqual({k: current[k] for k in first}, first)
        self.assertEqual(self.paths(7), first)
        self.assertTrue(all(current[f"f{t}"][0][1] == "Cleaning" for t in range(8, 16)))
        stable = current["f15"]
        self.commit(16, 23, [dict(note="Still cleaning the bowl.")], key="third")
        self.assertTrue(all(self.paths(23)[f"f{t}"] == stable for t in range(16, 24)))

    async def test_explicit_boundaries_subdivide_default_even_in_reversed_order(self):
        args = [
            dict(frame_id="f5", action="Drying", note="Drying the cup."),
            dict(note="The cup was cleaned."),
            dict(
                activity="Cleaning",
                phase="Cups",
                action="Rinsing",
                note="Rinsing cups.",
            ),
            dict(frame_id="f3", action="Scrubbing", note="Scrubbing the cup."),
        ]
        result = self.commit(0, 7, args)
        paths = self.paths(7)
        self.assertEqual(
            [paths[f"f{t}"][-1][1] for t in range(8)],
            ["Rinsing"] * 3 + ["Scrubbing"] * 2 + ["Drying"] * 3,
        )
        self.assertEqual(len({p[0][0] for p in paths.values()}), 1)
        self.assertEqual([r["frame_id"] for r in result], ["f5", None, None, "f3"])
        graph = self.store._snapshot("s", 7)
        for index in (1, 2):
            self.assertEqual(
                graph["nodes"][result[index]["observation_id"]]["frame_ids"], []
            )
        self.assertEqual(result[1]["path"][-1]["label"], "Drying")

    async def test_late_initial_boundary_requires_a_record_for_the_earlier_frames(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "without a complete named"):
            self.commit(
                0, 7, [dict(frame_id="f3", activity="Cleaning", note="Washing cups.")]
            )
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM hm_frames").fetchone()[0], 0
        )
        self.commit(
            0,
            7,
            [
                dict(
                    activity="Cleaning",
                    action="Inspecting cups",
                    note="Inspecting cups first.",
                ),
                dict(
                    frame_id="f3",
                    activity="Cleaning",
                    action="Washing cups",
                    note="Washing cups.",
                ),
            ],
        )
        paths = self.paths(7)
        self.assertEqual(set(paths), {f"f{t}" for t in range(8)})
        self.assertTrue(all(p[0][1] == "Cleaning" for p in paths.values()))
        self.assertNotIn("unassigned_frames", self.store.catalog("s", 7))
        self.assertFalse(
            any(
                n["label"] in UNKNOWN.values()
                for n in self.store._snapshot("s", 7)["nodes"].values()
            )
        )

    async def test_note_only_initialization_is_rejected_without_making_placeholders(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "explicit meaningful label"):
            self.commit(0, 7, [dict(note="A hand is visible.")])
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM hm_nodes").fetchone()[0], 0
        )
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM hm_frames").fetchone()[0], 0
        )

    async def test_batch_end_closes_after_all_observed_frames(self):
        self.commit(
            0,
            7,
            [dict(activity="Cooking", note="Finished the dish.", end_activity=True)],
        )
        self.assertTrue(all(p[0][1] == "Cooking" for p in self.paths(7).values()))
        self.assertTrue(
            all(v is None for v in self.store.recording_state("s", 7).values())
        )
        self.assertEqual(self.store.catalog("s", 7)["activity_count"], 1)

    async def test_text_end_follows_last_frame_and_precedes_later_text_updates(self):
        records = [
            dict(
                activity="Cooking",
                action="Mixing",
                note="Finished the dish.",
                end_activity=True,
            ),
            dict(frame_id="f7", action="Plating", note="Last plate is ready."),
        ]
        result = self.commit(0, 7, records)
        self.assertTrue(all(p[0][1] == "Cooking" for p in self.paths(7).values()))
        self.assertEqual(self.paths(7)["f7"][-1][1], "Plating")
        self.assertTrue(
            all(v is None for v in self.store.recording_state("s", 7).values())
        )
        marks = self.store.db.execute("SELECT count(*) FROM hm_marks").fetchone()[0]
        self.assertEqual(self.commit(0, 7, records), result)
        self.assertEqual(
            self.store.db.execute("SELECT count(*) FROM hm_marks").fetchone()[0], marks
        )
        self.commit(
            8,
            15,
            [*records[:1], dict(activity="Cleaning", note="Now cleaning up.")],
            key="next",
        )
        self.assertEqual(
            self.store.recording_state("s", 15)["activity"]["label"], "Cleaning"
        )
        self.assertTrue(all(p[0][1] == "Cooking" for p in self.paths(15).values()))

    async def test_no_frame_continuation_does_not_reparent_old_frames(self):
        self.commit(0, 7, [dict(activity="Cooking", note="Cooking a meal.")])
        first = self.paths(7)
        self.store.commit_turn(
            "s",
            [
                (
                    dict(
                        activity="Cleaning",
                        phase="Discussion",
                        action="Discussing cleanup",
                        note="Now discussing cleanup.",
                    ),
                    "text",
                )
            ],
            [scene(t) for t in range(8)],
            [],
            7,
        )
        self.assertEqual(self.paths(7), first)
        self.assertEqual(
            self.store.recording_state("s", 7)["activity"]["label"], "Cleaning"
        )

    async def test_later_unbound_declarations_do_not_guess_intra_batch_timestamps(self):
        result = self.commit(
            0,
            7,
            [
                dict(activity="Cooking", note="The meal was cooked."),
                dict(activity="Cleaning", note="Now cleaning up."),
            ],
        )
        self.assertTrue(all(p[0][1] == "Cooking" for p in self.paths(7).values()))
        graph = self.store._snapshot("s", 7)
        self.assertEqual(
            graph["nodes"][result[1]["observation_id"]]["time_range"], [7, 7]
        )
        self.assertEqual(
            self.store.recording_state("s", 7)["activity"]["label"], "Cleaning"
        )

    async def test_new_camera_at_prior_text_timestamp_uses_new_context(self):
        await self.store.record(
            "s",
            dict(
                activity="Discussion",
                phase="Planning",
                action="Discussing plans",
                note="Discussing plans.",
            ),
            [],
            0,
        )
        self.commit(
            0,
            3,
            [
                dict(activity="Cooking", action="Mixing", note="Mixing."),
                dict(frame_id="f0", action="Pouring", note="Pouring."),
            ],
        )
        for path in self.paths(3).values():
            self.assertEqual(path[0][1], "Cooking")
            self.assertEqual(path[-1][1], "Pouring")
        self.assertEqual(
            self.store.recording_state("s", 3)["action"]["label"], "Pouring"
        )

    async def test_retry_is_idempotent_and_changed_batch_scope_is_rejected(self):
        args = [
            dict(
                activity="Cooking",
                action="Mixing",
                new="activity",
                note="Mixing batter.",
            )
        ]
        first = self.commit(0, 7, args)
        tables = [
            "hm_nodes",
            "hm_frames",
            "hm_text_observations",
            "hm_marks",
            "hm_counters",
            "hm_receipts",
        ]
        before = {
            t: [tuple(r) for r in self.store.db.execute(f"SELECT * FROM {t}")]
            for t in tables
        }
        self.assertEqual(self.commit(0, 7, args), first)
        after = {
            t: [tuple(r) for r in self.store.db.execute(f"SELECT * FROM {t}")]
            for t in tables
        }
        self.assertEqual(before, after)
        with self.assertRaisesRegex(ValueError, "identity reused"):
            self.commit(1, 7, args)

    async def test_only_semantic_content_is_embedded_with_no_full_frame_fallback(self):
        await self.store.close()
        self.store = HierarchicalMemory(
            Path(self.temp.name),
            embedding={"base_url": "http://embedding.invalid/v1", "model": "SCRIPTED"},
        )
        await self.store.http.client.aclose()
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"data": [{"embedding": [1, 2, 3]}]})

        self.store.http.client = httpx.AsyncClient(
            transport=httpx.MockTransport(respond)
        )
        result = self.commit(
            0,
            7,
            [
                dict(
                    activity="Cooking",
                    phase="Preparation",
                    action="Mixing",
                    note="Mixing batter.",
                )
            ],
        )[0]
        await self.store.finish_index("s", 7, "turn-0")
        graph = self.store._snapshot("s", 7, vectors=True)
        for node in graph["nodes"].values():
            self.assertTrue(node["_text"])
            self.assertIsNone(node["_visual"])
        text = graph["nodes"][result["observation_id"]]
        self.assertEqual(text["frame_ids"], [])
        self.assertTrue(requests)
        encoded = json.dumps(requests)
        self.assertNotIn("Unclassified", encoded)
        self.assertNotIn("image_url", encoded)

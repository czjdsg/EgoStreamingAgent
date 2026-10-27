"""Text memory has its own identity/time and never invents image evidence."""

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from streaming_agent.agent_protocol import ContractError, validate
from streaming_agent.hierarchical_memory import HierarchicalMemory
from streaming_agent.memory_schema import memory_ids
from streaming_agent.real_time import epoch
from .fixtures_egocentric_memory import scene


def named(**fields):
    """Explicit named initial path for low-level storage fixtures."""
    return dict(
        activity="Preparing tea",
        phase="Preparation",
        action="Handling utensils",
        **fields,
    )


class TextMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.stores = []

    async def asyncTearDown(self):
        for store in self.stores:
            await store.close()
        self.temp.cleanup()

    def store(self, **kwargs):
        value = HierarchicalMemory(
            Path(self.temp.name) / str(len(self.stores)), **kwargs
        )
        self.stores.append(value)
        return value

    async def test_contract_allows_multiple_text_records_but_boxes_need_a_frame(self):
        hierarchy = dict(
            activity="Preparing tea", phase="Preparation", action="Inspecting utensils"
        )
        value = {
            "memory": [
                {**hierarchy, "note": "a kettle was used"},
                {
                    **hierarchy,
                    "note": "a cup is mentioned",
                    "entities": [{"name": "cup"}],
                },
            ]
        }
        self.assertEqual(
            validate(value, require_memory=True)["memory"], value["memory"]
        )
        value["memory"][1]["entities"][0]["bbox_1000"] = [0, 0, 500, 500]
        with self.assertRaises(ContractError):
            validate(value, require_memory=True)
        value["memory"][1]["frame_id"] = "f9"
        validate(value, require_memory=True)

    async def test_text_with_no_camera_is_persisted_browsable_and_searchable(self):
        store = self.store()
        receipt = await store.record(
            "s",
            {
                **named(),
                "note": "The silver thermos was used for tea.",
                "entities": [{"name": "silver thermos"}],
            },
            [],
            15,
            operation_id="text-1",
        )
        self.assertIsNone(receipt["frame_id"])
        self.assertEqual(receipt["evidence_type"], "text")
        self.assertIn(receipt["observation_id"], memory_ids(receipt))
        for table in ("frames", "hm_frames", "hm_annotations", "hm_crops"):
            self.assertEqual(
                store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
            )
        result = await store.search(
            "s", cutoff=15, arguments={"query": "thermos", "level": "observation"}
        )
        self.assertEqual(len(result["nodes"]), 1)
        hit = result["nodes"][0]
        self.assertEqual(hit["id"], receipt["observation_id"])
        self.assertEqual(hit["frame_ids"], [])
        self.assertEqual(hit["time_range"], [15, 15])
        self.assertEqual(hit["time_basis"], "recorded_at")
        self.assertEqual(len(hit["ancestors"]), 3)
        self.assertEqual(result["frames"], [])
        self.assertEqual(result["evidence_frame_ids"], [])
        direct = await store.browse(
            "s", {"node_id": hit["id"]}, 15, known_ids=memory_ids(receipt)
        )
        self.assertEqual(direct["node"]["notes"], hit["notes"])
        entity = await store.search(
            "s", cutoff=15, arguments={"entity_id": receipt["entities"][0]["entity_id"]}
        )
        self.assertTrue(entity["nodes"])
        self.assertEqual(entity["frames"], [])
        # Reopening must retain the independent record and its ID.
        path = store.directory
        await store.close()
        self.stores.remove(store)
        reopened = HierarchicalMemory(path)
        self.stores.append(reopened)
        self.assertEqual(
            (await reopened.browse("s", {"node_id": hit["id"]}, 15))["node"],
            direct["node"],
        )

    async def test_mixed_batch_orders_explicit_frames_without_binding_text(self):
        store = self.store()
        frames = [scene(t) for t in range(8)]
        # Boundary records are out of order; an image-free initial state covers f0.
        args = [
            {
                "start_frame_id": "f5",
                "frame_id": "f5",
                "action": "Dry cup",
                "note": "drying",
            },
            {"note": "A cup has been washed and dried."},
            {
                "frame_id": "f3",
                "start_frame_id": "f3",
                "activity": "Clean dishes",
                "phase": "Cups",
                "action": "Wash cup",
                "note": "washing",
            },
            {"note": "The cup can now be put away."},
            {
                "activity": "Clean dishes",
                "phase": "Cups",
                "action": "Inspect cup",
                "note": "Inspecting the cup before washing.",
            },
        ]
        receipts = store.commit_turn(
            "s", [(v, f"r{i}") for i, v in enumerate(args)], frames, frames, 7
        )
        self.assertEqual(
            [r["frame_id"] for r in receipts], ["f5", None, "f3", None, None]
        )
        self.assertEqual(
            store.db.execute("SELECT count(*) FROM hm_frames").fetchone()[0], 8
        )
        self.assertEqual(
            store.db.execute(
                "SELECT count(*) FROM hm_annotations WHERE frame_id='f0'"
            ).fetchone()[0],
            0,
        )
        graph = store._snapshot("s", 7)
        for i in (1, 3, 4):
            leaf = graph["nodes"][receipts[i]["observation_id"]]
            self.assertEqual(leaf["frame_ids"], [])
            self.assertEqual(leaf["time_range"], [7, 7])
        self.assertEqual(store.recording_state("s", 7)["action"]["label"], "Dry cup")
        for node in graph["nodes"].values():
            for child in node["children"]:
                self.assertLessEqual(
                    node["time_range"][0], graph["nodes"][child]["time_range"][0]
                )
                self.assertGreaterEqual(
                    node["time_range"][1], graph["nodes"][child]["time_range"][1]
                )

    async def test_pure_text_embeddings_and_ancestors_never_request_an_image(self):
        store = self.store(
            embedding={"base_url": "http://embedding.invalid/v1", "model": "SCRIPTED"}
        )
        await store.http.client.aclose()
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"data": [{"embedding": [1, 2, 3]}]})

        store.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        receipt = await store.record(
            "s",
            {
                "activity": "Preparing tea",
                "phase": "Heating water",
                "action": "Heating water in a kettle",
                "note": "Water is heating in the kettle.",
            },
            [],
            4,
        )
        self.assertEqual(receipt["index"]["status"], "ready")
        graph = store._snapshot("s", 4, vectors=True)
        for node in graph["nodes"].values():
            self.assertTrue(node["_text"])
            self.assertIsNone(node["_visual"])
        hit = await store.search(
            "s", cutoff=4, arguments={"query": "kettle", "level": "observation"}
        )
        self.assertIn("hierarchical_text_vector", hit["nodes"][0]["match_sources"])
        self.assertTrue(requests)
        self.assertNotIn("image_url", json.dumps(requests))

    async def test_text_entity_reference_does_not_inherit_another_occurrences_crop(
        self,
    ):
        store = self.store(
            embedding={"base_url": "http://embedding.invalid/v1", "model": "SCRIPTED"}
        )
        await store.http.client.aclose()
        store.http.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"data": [{"embedding": [1, 2, 3]}]})
            )
        )
        visual = await store.record(
            "s",
            {
                **named(),
                "frame_id": "f0",
                "note": "A red cup is visible",
                "entities": [{"name": "red cup", "bbox_1000": [0, 0, 500, 500]}],
            },
            [scene(0)],
            0,
        )
        entity = visual["entities"][0]["entity_id"]
        text = await store.record(
            "s",
            {"note": "The red cup was useful.", "entities": [{"id": entity}]},
            [],
            1,
        )
        graph = store._snapshot("s", 1, vectors=True)
        self.assertTrue(graph["entities"][entity]["_visual"])
        self.assertIsNone(graph["nodes"][text["observation_id"]]["_visual"])
        results = await store.search(
            "s",
            cutoff=1,
            arguments={"node_id": text["observation_id"], "level": "observation"},
        )
        self.assertEqual(results["frames"], [])
        self.assertEqual(results["evidence_frame_ids"], [])

    async def test_text_time_filters_are_causal_and_keep_the_original_parent(self):
        store = self.store()
        first = await store.record(
            "s",
            {
                "activity": "Cooking",
                "phase": "Preparation",
                "action": "Preparing a meal",
                "note": "A meal is being prepared.",
            },
            [],
            10,
        )
        await store.record(
            "s",
            {
                "activity": "Cleaning",
                "phase": "Counters",
                "action": "Cleaning the counter",
                "note": "The counter is being cleaned.",
            },
            [],
            20,
        )
        graph = store._snapshot("s", 20)
        self.assertEqual(
            graph["nodes"][first["observation_id"]]["parent"], first["path"][-1]["id"]
        )
        self.assertEqual(store.catalog("s", 9)["activity_count"], 0)
        result = await store.browse(
            "s", {"level": "observation", "time_range": {"end": 15}}, 20
        )
        self.assertEqual([n["id"] for n in result["nodes"]], [first["observation_id"]])

    async def test_text_batch_rolls_back_all_storage_on_late_semantic_error(self):
        store = self.store()
        records = [
            (named(note="one", entities=[{"name": "cup", "new_instance": True}]), "a"),
            (dict(note="two", entities=[{"name": "cup", "new_instance": True}]), "b"),
            (dict(note="ambiguous", entities=[{"name": "cup"}]), "c"),
        ]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            store.commit_turn("s", records, [scene(0)], [scene(0)], 0)
        for table in (
            "frames",
            "hm_frames",
            "hm_text_observations",
            "hm_nodes",
            "hm_receipts",
            "hm_counters",
            "ego_entities",
        ):
            self.assertEqual(
                store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0],
                0,
                table,
            )

    async def test_text_receipt_is_idempotent_and_same_time_can_start_after_end(self):
        store = self.store()
        args = {
            "activity": "Drinking tea",
            "phase": "Serving",
            "action": "Drink tea",
            "note": "Tea drinking ended.",
            "end_activity": True,
        }
        first = await store.record("s", args, [], 10, operation_id="once")
        again = await store.record("s", args, [], 10, operation_id="once")
        self.assertEqual(first, again)
        self.assertEqual(
            store.db.execute("SELECT count(*) FROM hm_text_observations").fetchone()[0],
            1,
        )
        self.assertTrue(all(v is None for v in store.recording_state("s", 10).values()))
        second = await store.record(
            "s",
            {
                "activity": "Washing dishes",
                "phase": "Cleanup",
                "action": "Washing cups",
                "note": "Now washing dishes.",
            },
            [],
            10,
        )
        self.assertEqual(
            store.recording_state("s", 10)["activity"]["label"], "Washing dishes"
        )
        self.assertNotEqual(first["path"][0]["id"], second["path"][0]["id"])

    async def test_text_wall_time_respects_indexing_and_injection_switches(self):
        when = epoch("2026-10-17T08:30:00+08:00")
        store = self.store(real_time_enabled=True, real_time_injection=False)
        await store.record(
            "s", named(note="Breakfast was prepared."), [], 20, recorded_at=when
        )
        args = {"level": "observation", "wall_time": {"date": "2026-10-17", "hour": 8}}
        result = await store.browse("s", args, 20)
        self.assertEqual(result["total"], 1)
        self.assertNotIn("2026-", json.dumps(result))
        store.clock["inject"] = True
        self.assertEqual(
            (await store.browse("s", args, 20))["nodes"][0]["wall_time"],
            ["2026-10-17T08:30:00+08:00"] * 2,
        )
        off = self.store()
        await off.record("s", named(note="Breakfast"), [], 20, recorded_at=when)
        self.assertIsNone(
            off.db.execute("SELECT captured_at FROM hm_text_observations").fetchone()[0]
        )

    async def test_adding_text_table_preserves_existing_frame_memory(self):
        store = self.store()
        old = await store.record(
            "s", named(frame_id="f0", note="original frame note"), [scene(0)], 0
        )
        # Simulate reopening an older hierarchy DB, which has no text table.
        store.db.execute("DROP TABLE hm_text_observations")
        store.db.commit()
        path = store.directory
        await store.close()
        self.stores.remove(store)
        upgraded = HierarchicalMemory(path)
        self.stores.append(upgraded)
        text = await upgraded.record("s", {"note": "independent text note"}, [], 1)
        graph = upgraded._snapshot("s", 1)
        self.assertEqual(
            graph["nodes"][old["observation_id"]]["notes"], ["original frame note"]
        )
        self.assertEqual(graph["nodes"][text["observation_id"]]["frame_ids"], [])
        self.assertNotEqual(old["observation_id"], text["observation_id"])

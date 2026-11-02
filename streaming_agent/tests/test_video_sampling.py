import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.video_sampling import frame_count, prepare_video, validate_metadata
from streaming_agent.wearable import plan, run_case
from .fixtures_react import Model, Workers, add, output, say
from .test_wearable import cache_metadata, cache_steps


def frames(count):
    return [
        {
            "time": float(i),
            "source_time": float(i),
            "source_frame_index": i,
            "frame": f"{i}.jpg",
            "sha256": "unused",
        }
        for i in range(count)
    ]


class SamplingTests(unittest.IsolatedAsyncioTestCase):
    def test_grid_covers_gaps_and_batches_do_not_drop_or_repeat_frames(self):
        row = {
            "video_path": "x.mp4",
            "video_intervals": [[0, 2.5], [7.5, 9]],
            "questions": ["Q1", "Q2"],
            "answers": ["SECRET", "SECRET"],
        }
        for batch in (1, 2, 8, 16):
            result = plan("egoconv", row, frames(12), frame_batch=batch, duration=11.2)
            self.assertEqual(
                [s["time"] for o in result for s in o["frames"]], list(range(12))
            )
            self.assertTrue(all(len(o["frames"]) <= batch for o in result))
            self.assertEqual(
                [(o["video_time"], o["text"]) for o in result if o["text"]],
                [(2.5, "Q1"), (9, "Q2")],
            )
            self.assertTrue(
                all(
                    s["source_time"] <= o["video_time"]
                    for o in result
                    for s in o["frames"]
                )
            )
            self.assertNotIn("SECRET", json.dumps(result))
            self.assertEqual(result[-1]["video_time"], 11.2)

    def test_fractional_frame_rate_and_no_extra_end_frame(self):
        row = {"video_path": "x.mp4", "question": "Q", "mcq_options": "A B C D"}
        steps = [
            {**s, "time": i / 2, "source_time": i / 2} for i, s in enumerate(frames(5))
        ]
        result = plan(
            "egolongqa", row, steps, frame_batch=2, sample_fps=2, duration=2.5
        )
        self.assertEqual(sum(len(o["frames"]) for o in result), 5)
        self.assertEqual(result[-1]["video_time"], 2.5)
        self.assertEqual([o["answer_index"] for o in result], [None, None, 0])
        self.assertEqual(frame_count(1200.4667, 1), 1201)
        self.assertEqual(frame_count(600, 1), 600)

    def test_scoring_gaps_and_zero_length_intervals_do_not_inject_frames(self):
        row = {
            "video_path": "x.mp4",
            "query": "Help",
            "video_intervals": [[0, 1], [4, 4], [4, 6]],
        }
        result = plan("egoproactive", row, frames(7), frame_batch=1)
        self.assertEqual(
            [s["time"] for o in result for s in o["frames"]], list(range(7))
        )
        self.assertEqual(
            [
                (o["video_time"], o["score_interval"])
                for o in result
                if o["answer_index"] is not None
            ],
            [(1, 0), (4, 1), (6, 2)],
        )
        self.assertTrue(
            all(
                o["score_interval"] is None for o in result if o["video_time"] in (2, 3)
            )
        )

    @unittest.skip('Retired trigger/rearm action or armed-event lifecycle; v30 ongoing tasks speak/use tools directly.')
    async def test_proactive_earlier_speech_is_not_lost_when_interval_ends_silent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "inputs/egoproactive/x.mp4"
            folder.mkdir(parents=True)
            steps = cache_steps()
            for step in steps:
                raw = b"synthetic test bytes"
                (root / step["frame"]).write_bytes(raw)
                step["sha256"] = hashlib.sha256(raw).hexdigest()
            (folder / "manifest.json").write_text(json.dumps(steps))
            (folder / "video_metadata.json").write_text(
                json.dumps(cache_metadata(steps))
            )

            def respond(data, n):
                if n == 1:
                    return output(
                        tasks=[add(text="Help", quote="Help", mode="guidance")]
                    )
                if data["observation_cutoff"] == 2:
                    return output(
                        tasks=[{"op": "trigger", "task_id": "T1"}],
                        speech=say("Important intervention"),
                    )
                return output()

            prediction, report = await run_case(
                "egoproactive",
                {"video_path": "x.mp4", "query": "Help", "video_intervals": [[0, 5]]},
                {
                    "foreground": {"model": "scripted"},
                    "runtime": {"input_buffer_frames": 1, "observation_interval": 0},
                },
                {"prepared_roots": [str(root)]},
                root / "out",
                foreground=Model(respond),
                workers=Workers(),
            )
            self.assertEqual(report["status"], "completed", report)
            self.assertEqual(
                prediction["answers"], ["$interrupt$Important intervention"]
            )
            self.assertEqual(report["observations"][-2]["utterances"], [])

    def test_legacy_cache_cannot_masquerade_as_continuous(self):
        with self.assertRaisesRegex(ValueError, "Legacy interval"):
            validate_metadata({"sample_rate_hz": 1}, cache_steps(), 1)
        incomplete = cache_steps()
        incomplete.pop(2)
        with self.assertRaisesRegex(ValueError, "complete fixed-fps"):
            validate_metadata(cache_metadata(cache_steps()), incomplete, 1)

    def test_preparation_reuses_original_indices_and_decodes_missing_gap(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new, reused = root / "old", root / "new", root / "reused"
            video = root / "x.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 32)
            )
            self.assertTrue(writer.isOpened())
            for i in range(12):
                writer.write(np.full((32, 32, 3), i * 15, dtype=np.uint8))
            writer.release()
            folder = old / "inputs/egoconv/x.mp4"
            folder.mkdir(parents=True)
            capture = cv2.VideoCapture(str(video))
            sparse = []
            for i in (0, 8, 11):
                capture.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, pixels = capture.read()
                self.assertTrue(ok)
                ok, jpg = cv2.imencode(".jpg", pixels)
                image = folder / f"{i}.jpg"
                image.write_bytes(jpg.tobytes())
                sparse.append(
                    {
                        "time": i / 4,
                        "source_time": i / 4,
                        "source_frame_index": i,
                        "frame": str(image.relative_to(old)),
                        "sha256": hashlib.sha256(jpg.tobytes()).hexdigest(),
                    }
                )
            capture.release()
            (folder / "manifest.json").write_text(json.dumps(sparse))
            old_bytes = (folder / "manifest.json").read_bytes()
            (folder / "video_metadata.json").write_text(
                json.dumps(
                    {
                        "source": str(video),
                        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                        "fps": 4.0,
                        "nframes": 12,
                        "actual_duration": 3.0,
                    }
                )
            )
            row = {"video_path": "x.mp4"}
            result = prepare_video({"prepared_roots": [str(old)]}, "egoconv", row, new)
            self.assertEqual(
                (result["frames"], result["reused"], result["decoded"]), (3, 2, 1)
            )
            manifest = new / "inputs/egoconv/x.mp4/manifest.json"
            steps = json.loads(manifest.read_text())
            self.assertEqual([s["source_frame_index"] for s in steps], [0, 4, 8])
            self.assertEqual((folder / "manifest.json").read_bytes(), old_bytes)
            image = cv2.imread(str(new / steps[1]["frame"]))
            self.assertGreater(float(image.mean()), 45)
            self.assertLess(float(image.mean()), 75)
            video.unlink()
            result = prepare_video(
                {"prepared_roots": [str(new)]}, "egoconv", row, reused
            )
            self.assertEqual((result["reused"], result["decoded"]), (3, 0))
            self.assertEqual(
                prepare_video({}, "egoconv", row, reused)["status"], "verified_existing"
            )

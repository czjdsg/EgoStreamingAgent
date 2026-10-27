import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from streaming_agent.settings import resolve_settings
from streaming_agent.wearable import load_frames, plan, run_case
from .fixtures_react import Model, Workers, output


def cache_steps():
    return [
        {
            "time": float(i),
            "source_time": float(i),
            "source_frame_index": i,
            "turn": i // 3,
            "interval_end": i % 3 == 2,
            "frame": f"{i}.jpg",
            "sha256": "pending",
        }
        for i in range(6)
    ]


def cache_metadata(steps):
    return {
        "sampling_policy": "fixed_fps_continuous",
        "sample_rate_hz": 1.0,
        "fps": 1.0,
        "nframes": len(steps),
        "actual_duration": float(len(steps)),
    }


class WearableTests(unittest.IsolatedAsyncioTestCase):
    def test_conv_only_current_question_and_no_annotated_history(self):
        row = {
            "video_path": "x.mp4",
            "video_intervals": [[0, 3], [3, 6]],
            "questions": ["Q1", "Q2"],
            "answers": ["SECRET1", "SECRET2"],
            "dialog": ["SECRET3"],
        }
        steps = cache_steps()
        result = plan("egoconv", row, steps)
        self.assertEqual([o["text"] for o in result], ["Q1", "Q2"])
        self.assertNotIn("SECRET", json.dumps(result))
        self.assertTrue(all(f["source_time"] <= 3 for f in result[0]["frames"]))
        poisoned = copy.deepcopy(row)
        poisoned["answers"], poisoned["dialog"] = ["REPLACED"], "REPLACED"
        self.assertEqual(plan("egoconv", poisoned, steps), result)

    def test_proactive_initial_query_only_and_causal_candidate_times(self):
        row = {
            "video_path": "x.mp4",
            "video_intervals": [[0, 3], [3, 6]],
            "query": "Help cook",
            "dialog": ["gold"],
            "answers": ["gold", "gold"],
        }
        result = plan("egoproactive", row, cache_steps(), frame_batch=2)
        self.assertEqual([o["text"] for o in result], ["Help cook", None, None, None])
        self.assertEqual([o["video_time"] for o in result], [0, 2, 3, 6])
        self.assertEqual([len(o["frames"]) for o in result], [1, 2, 1, 2])
        self.assertEqual(
            [s["time"] for o in result for s in o["frames"]], list(range(6))
        )

    def test_longqa_full_causal_scan_then_one_question(self):
        row = {
            "video_path": "x.mp4",
            "question": "Where?",
            "mcq_options": "A. Here B. There C. Outside D. Inside",
            "mcq_answer": "SECRET",
        }
        result = plan("egolongqa", row, cache_steps(), frame_batch=2)
        self.assertEqual([o["text"] is None for o in result], [True, True, False])
        self.assertEqual([o["answer_index"] for o in result], [None, None, 0])
        self.assertNotIn("SECRET", json.dumps(result))

    def test_future_or_reordered_cache_is_rejected(self):
        row = {"video_path": "x.mp4", "question": "Where?", "mcq_options": "A B C D"}
        steps = cache_steps()
        steps[0]["source_time"] = 2
        with self.assertRaises(ValueError):
            plan("egolongqa", row, steps)
        with self.assertRaises(ValueError):
            plan("egolongqa", row, list(reversed(cache_steps())))

    def test_corrupt_cached_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "0.jpg").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_frames(root, cache_steps()[:1])

    async def test_proactive_failure_is_missing_prediction_not_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root / "inputs/egoproactive/x.mp4"
            case.mkdir(parents=True)
            steps = cache_steps()[:3]
            for step in steps:
                raw = b"mock JPEG bytes"
                (root / step["frame"]).write_bytes(raw)
                step["sha256"] = hashlib.sha256(raw).hexdigest()
            (case / "manifest.json").write_text(json.dumps(steps))
            (case / "video_metadata.json").write_text(json.dumps(cache_metadata(steps)))
            row = {"video_path": "x.mp4", "query": "Help", "video_intervals": [[0, 3]]}
            cfg = resolve_settings(
                {"foreground": {"model": "scripted"}, "runtime": {"max_attempts": 1, "skip_invalid_turns": False}},
                benchmark="egoproactive",
            )
            prediction, report = await run_case(
                "egoproactive",
                row,
                cfg,
                {"prepared_roots": [str(root)]},
                root / "out",
                foreground=Model(lambda d, n: {"speech": {"text": 123}}),
                workers=Workers(),
            )
            self.assertEqual(report["status"], "failed")
            self.assertEqual(prediction["answers"], [])
            self.assertFalse((root / "out/profile").exists())

    async def test_json_silence_and_speech_export_with_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root / "inputs/egoconv/x.mp4"
            case.mkdir(parents=True)
            steps = cache_steps()
            for step in steps:
                raw = b"mock JPEG bytes"
                (root / step["frame"]).write_bytes(raw)
                step["sha256"] = hashlib.sha256(raw).hexdigest()
            (case / "manifest.json").write_text(json.dumps(steps))
            (case / "video_metadata.json").write_text(json.dumps(cache_metadata(steps)))
            row = {
                "video_path": "x.mp4",
                "questions": ["Q1", "Q2"],
                "video_intervals": [[0, 3], [3, 6]],
            }
            def respond(d,n):
                if d['event']!='user':return output()
                user=d['user_inputs'][-1];tid='task_'+user['id']
                return output(tasks=[{'op':'add','task_id':tid,'mode':'question','text':user['text']},
                    {'op':'terminate','task_id':tid}],speech='Answer '+user['text'])
            model=Model(respond)
            cfg = resolve_settings(
                {"foreground": {"model": "scripted"}},
                benchmark="egoconv",
                input_buffer_frames=1,
            )
            prediction, report = await run_case(
                "egoconv",
                row,
                cfg,
                {"prepared_roots": [str(root)]},
                root / "out",
                foreground=model,
                workers=Workers(),
            )
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["frame_batch"], 1)
            self.assertTrue(
                all(len(o["frame_ids"]) == 1 for o in report["observations"])
            )
            self.assertEqual(prediction["answers"], ["Answer Q1", "Answer Q2"])
            self.assertTrue(
                any(
                    json.loads(m["content"])["speech"] == "Answer Q1"
                    for m in model.calls[-1]
                    if m["role"] == "assistant"
                )
            )

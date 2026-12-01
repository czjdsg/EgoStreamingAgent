"""Wearable-AI evaluation using verified, already prepared first-person frames.

Only questions/query/options enter inference. Reference answers and annotated
dialogs are never input. Every sample owns a fresh Session and preference store.
Model output stays JSON; official proactive tags exist only in prediction export.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

from .agent_context import AgentConfig
from .foreground import ForegroundClient
from .runtime import HarnessError, Session
from .settings import add_input_buffer_argument, profile_store, resolve_settings
from .types import Frame
from .video_sampling import (
    POLICY,
    prepare_video,
    sampling_rate,
    validate_grid,
    validate_metadata,
)
from .workers import Workers

TASKS = ("egoproactive", "egoconv", "egolongqa")
TASK_INSTRUCTIONS = {
    "egoproactive": "Use one mode=guidance task with a new task_id for the initial request, even if it says remind/watch. Keep it active throughout the stream; do not terminate. Give brief, grounded next steps/corrections/warnings in speech.text with that task_id in speech.focus only when useful; otherwise stay silent. Use your earlier replies to avoid repeated advice. Avoid generic tutorials and benchmark tags.",
    "egoconv": "Register each arriving question as mode=question with a new task_id. Answer concisely using evidence through the question's time and earlier dialogue. Call at most one tool per turn; consume its result in a later external observation, preserving the question's evidence cutoff. Submit speech.text with that task_id in speech.focus and terminate(task_id) in the SAME output; only that speech is scored. Never anticipate later questions or reference answers.",
    "egolongqa": "Observe in order; stay silent with tasks empty before the question. Register it as mode=choice with a new task_id, retaining the question and ALL labeled options. Use current context and retrieve earlier evidence if needed. Call at most one tool per turn; consume its result in a later external observation, preserving the question's evidence cutoff. Submit only an option letter in speech.text with that task_id in speech.focus plus terminate(task_id) in the SAME output; the first submission is final. No interim progress speech.",
}


def read_jsonl(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sample_timeout(value):
    if value.lower() in {"none", "unlimited", "off"}:
        return None
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use positive seconds or 'none'") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Use positive seconds or 'none'")
    return seconds


def validate_row(task, row):
    if Path(row["video_path"]).name != row["video_path"]:
        raise ValueError("video_path must be a basename")
    if task == "egolongqa":
        if not row.get("question") or not row.get("mcq_options"):
            raise ValueError("Missing LongQA question/options")
        return
    intervals = row["video_intervals"]
    if not intervals or (task == "egoconv" and len(intervals) != len(row["questions"])):
        raise ValueError("Invalid conversation intervals/questions")
    previous = 0
    for start, end in intervals:
        if (
            not all(math.isfinite(t) for t in (start, end))
            or not previous <= start <= end
        ):
            raise ValueError("Invalid, overlapping or reversed interval")
        previous = end
    if task == "egoproactive" and not row.get("query"):
        raise ValueError("Missing initial query")


def annotation_path(sources, task):
    return (
        Path(sources["annotation_root"])
        / task
        / f"wearable_ai_2026_{task}_val_700.jsonl"
    )


def cache_path(sources, task, row, *, sample_fps=None):
    for root in sources["prepared_roots"]:
        path = Path(root) / "inputs" / task / row["video_path"] / "manifest.json"
        if path.is_file():
            if sample_fps is not None:
                metadata_path = path.parent / "video_metadata.json"
                if not metadata_path.is_file():
                    continue
                metadata = json.loads(metadata_path.read_text())
                if (
                    metadata.get("sampling_policy") != POLICY
                    or metadata.get("sample_rate_hz") != sample_fps
                ):
                    continue
            return Path(root), path
    policy = f"continuous {sample_fps:g} fps " if sample_fps is not None else ""
    raise FileNotFoundError(
        f"No {policy}prepared frame manifest: {task}/{row['video_path']}"
    )


def inventory(sources, *, sample_fps=1.0):
    report = {
        "source": "facebook/wearable-ai",
        "tasks": {},
        "audio": "official videos are audio-stripped",
        "sampling_policy": POLICY,
        "sample_fps": sampling_rate(sample_fps),
    }
    for task in TASKS:
        path = annotation_path(sources, task)
        rows = read_jsonl(path)
        missing, invalid, prepared, legacy = [], {}, 0, 0
        for row in rows:
            try:
                validate_row(task, row)
            except ValueError as exc:
                invalid[row["video_path"]] = str(exc)
                continue
            try:
                cache_path(sources, task, row, sample_fps=sample_fps)
                prepared += 1
            except FileNotFoundError:
                missing.append(row["video_path"])
                try:
                    cache_path(sources, task, row)
                    legacy += 1
                except FileNotFoundError:
                    pass
        original = sources.get("original_video_dirs", {}).get(task)
        report["tasks"][task] = {
            "annotations": len(rows),
            "annotation_path": str(path),
            "annotation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "prepared_valid_samples": prepared,
            "legacy_cached_samples_requiring_preparation": legacy,
            "missing_prepared": missing,
            "invalid_annotations": invalid,
            "original_video_dir": original,
            "original_files": (
                len(list(Path(original).glob("*.mp4"))) if original else 0
            ),
            "verification": "manifest presence only; selected image bytes verified during each run",
        }
    return report


def prepare_missing(sources, destination, *, sample_fps=1.0):
    """Prepare full-video fixed-rate caches without modifying previous runs."""
    results = []
    for task in TASKS:
        for row in read_jsonl(annotation_path(sources, task)):
            try:
                validate_row(task, row)
                results.append(
                    prepare_video(sources, task, row, destination, sample_fps)
                )
            except Exception as exc:
                results.append(
                    {
                        "task": task,
                        "video": row["video_path"],
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    dump(Path(destination) / "preparation.json", results)
    return results


def plan(task, row, steps, *, frame_batch=16, sample_fps=1.0, duration=None):
    """Continuous frames; annotations only schedule user/scoring events.

    Event boundaries flush a partial input buffer. Every grid frame occurs once,
    including frames in annotation gaps. Score indices never enter model input.
    """
    validate_row(task, row)
    sample_fps = sampling_rate(sample_fps)
    if type(frame_batch) is not int or frame_batch < 1 or not steps:
        raise ValueError("Need frames and a positive integer batch size")
    if duration is None:
        duration = steps[-1]["time"] + 1 / sample_fps
    validate_grid(steps, sample_fps=sample_fps, duration=duration)
    if task == "egolongqa":
        events = [
            (
                duration,
                row["question"]
                + "\n"
                + row["mcq_options"]
                + "\nAnswer with only the option letter (A, B, C, or D).",
                0,
            )
        ]
    else:
        events = [
            (end, row["questions"][turn] if task == "egoconv" else None, turn)
            for turn, (_, end) in enumerate(row["video_intervals"])
        ]
        if task == "egoproactive":
            if events[0][0] == 0:
                events[0] = (0, row["query"], 0)
            else:
                events.insert(0, (0, row["query"], None))
        if duration > events[-1][0]:
            events.append((duration, None, None))
    observations, cursor = [], 0
    for cutoff, text, answer_index in events:
        end = cursor
        while end < len(steps) and steps[end]["time"] <= cutoff:
            end += 1
        pending = steps[cursor:end]
        batches = [
            pending[i : i + frame_batch] for i in range(0, len(pending), frame_batch)
        ] or [[]]
        for i, batch in enumerate(batches):
            final = i == len(batches) - 1
            time = cutoff if final else batch[-1]["time"]
            score_interval = None
            if task == "egoproactive":
                # Adjacent intervals share a boundary; assign an unmarked tick to
                # the earlier interval once. Explicit end events own their index,
                # including zero-duration intervals.
                score_interval = (
                    answer_index
                    if final and answer_index is not None
                    else next(
                        (
                            j
                            for j, (a, b) in enumerate(row["video_intervals"])
                            if a <= time <= b
                        ),
                        None,
                    )
                )
            observations.append(
                {
                    "video_time": time,
                    "frames": batch,
                    "text": text if final else None,
                    "answer_index": answer_index if final else None,
                    "score_interval": score_interval,
                }
            )
        cursor = end
    if cursor != len(steps):
        raise ValueError("Sampling plan left video frames unobserved")
    return observations


def load_frames(root, steps):
    frames = []
    for step in steps:
        path = (root / step["frame"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Cached frame escapes source root")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != step["sha256"]:
            raise ValueError(f"Cached frame hash mismatch: {step['frame']}")
        frame = Frame(
            f"f{step['source_frame_index']}",
            float(step["source_time"]),
            "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
            step["source_frame_index"],
        )
        if frames and frames[-1].id == frame.id:
            continue
        frames.append(frame)
    return frames


async def settle(session, timeout, *, terminal_only=False, source_input_ids=None,
                 on_delivery=None):
    """Deliver this foreground turn's speech while tools continue asynchronously."""
    deadline = None if timeout is None else time.monotonic() + timeout
    utterances = []
    from .answer_selection import delivered_terminal_tasks,terminal_tasks
    locked=delivered_terminal_tasks(session)
    expected=set(source_input_ids) if source_input_ids is not None else None
    submitted=False
    for _ in range(session.config.max_result_turns + 2):
        remaining = None if deadline is None else max(0, deadline - time.monotonic())
        if not await session.wait_idle(remaining, include_tools=False):
            raise TimeoutError("Foreground exceeded sample budget")
        ready = [
            j
            for j in session.jobs.values()
            if j["kind"] == "answer" and j["status"] == "ready"
        ]
        for reply in ready:
            targets=terminal_tasks(reply)
            count=not submitted and bool(targets-locked) and (
                expected is None or bool(expected.intersection(reply.get('source_input_ids',()))))
            await session.acknowledge(reply["id"])
            if not terminal_only or count:
                utterances.append(reply["result"]["text"])
                if on_delivery is not None:
                    await on_delivery(reply)
            if targets:locked.update(targets)
            if terminal_only and count:submitted=True
        if session.last_decision and session.last_decision["status"] == "error":
            raise HarnessError(
                session.last_decision.get("error_code", "foreground_error"),
                session.last_decision["error"],
            )
        if not ready:
            return utterances
    raise RuntimeError("Delivery loop exceeded its budget")


async def run_case(
    task,
    row,
    settings,
    sources,
    directory,
    *,
    frame_batch=None,
    timeout=300,
    foreground=None,
    workers=None,
):
    directory = Path(directory)
    if (directory / "report.json").exists():
        raise FileExistsError(
            "Use a fresh output directory; existing results are preserved"
        )
    directory.mkdir(parents=True, exist_ok=True)
    prediction = {
        "video_path": row["video_path"],
        **({"mcq_answer": ""} if task == "egolongqa" else {"answers": []}),
    }
    report = {
        "task": task,
        "video_path": row["video_path"],
        "status": "running",
        "history": "own_model_replies",
        "audio": "disabled",
        "observations": [],
        "inference_seconds": 0.0,
    }
    session = profile = None
    own_foreground, own_workers = foreground is None, workers is None
    started = time.monotonic()
    try:
        validate_row(task, row)
        settings = resolve_settings(settings, input_buffer_frames=frame_batch)
        sample_fps = sampling_rate(settings.get("sampling", {}).get("fps", 1.0))
        root, manifest = cache_path(sources, task, row, sample_fps=sample_fps)
        steps = json.loads(manifest.read_text())
        metadata_path = manifest.parent / "video_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        validate_metadata(metadata, steps, sample_fps)
        settings.pop("transcription", None)
        settings["foreground"]["task_instructions"] = TASK_INSTRUCTIONS[task]
        # Even an explicit memory-on ablation cannot leak preference state across examples.
        settings["profile_memory"] = {
            "directory": str(directory / "profile"),
            "profile_id": "sample",
        }
        cfg = AgentConfig(**settings.get("runtime", {}))
        frame_batch = cfg.input_buffer_frames
        observations = plan(
            task,
            row,
            steps,
            frame_batch=frame_batch,
            sample_fps=sample_fps,
            duration=metadata["actual_duration"],
        )
        foreground = foreground or ForegroundClient(settings["foreground"])
        workers = workers or Workers(settings, directory / "evidence")
        profile = profile_store(settings, directory / "profile")
        session = Session(
            "sample", foreground, workers, directory / "trace", cfg, profiles=profile
        )
        dump(
            directory / "execution_settings.json",
            {
                "runtime": cfg.__dict__,
                "sampling": {"policy": POLICY, "fps": sample_fps},
                "foreground": {
                    k: settings["foreground"].get(k)
                    for k in (
                        "model",
                        "max_tokens",
                        "compaction_max_tokens",
                        "transport_attempts",
                        "output_format",
                        "image_transport",
                        "task_instructions",
                    )
                },
                "background_configured": bool(settings.get("background")),
                "foreground_temperature": settings["foreground"].get("temperature", 1.0),
                "embedding_model": (settings.get("embedding") or {}).get("model"),
                "source_files_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in Path(__file__).parent.glob("*.py")
                },
            },
        )
        report.update(
            source_manifest=str(manifest),
            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            available_cached_frames=len(steps),
            input_policy=POLICY,
            sample_fps=sample_fps,
            actual_duration=metadata["actual_duration"],
            source_metadata_sha256=hashlib.sha256(
                metadata_path.read_bytes()
            ).hexdigest(),
            frame_batch=frame_batch,
            features=session.state()["features"],
            foreground_model=settings["foreground"]["model"],
            visual_retrieval=(
                "embedding" if settings.get("embedding") else "recency_unranked"
            ),
            expected_observations=len(observations),
            sample_budget_seconds=timeout,
        )
        interval_utterances = {
            i: [] for i in range(len(row.get("video_intervals", [])))
        }

        def update_terminal_predictions():
            from .answer_selection import first_submission
            if task == 'egoconv':
                for n, uid in enumerate(session.inputs):
                    if n >= len(prediction['answers']):
                        break
                    submitted = first_submission(session, {uid})
                    if submitted:
                        prediction['answers'][n] = submitted['text'].strip()
            elif task == 'egolongqa':
                submitted = first_submission(session, set(session.inputs))
                if submitted:
                    answer = submitted['text'].strip()
                    if len(answer) != 1 or answer not in 'ABCD':
                        raise HarnessError('invalid_answer_format',
                            'LongQA requires one option letter; no guessed answer extraction')
                    prediction['mcq_answer'] = answer

        def save_progress():
            update_terminal_predictions()
            report.update(session.skip_report())
            dump(directory / 'prediction.json', prediction)
            dump(directory / 'progress.json', report)

        for index, observation in enumerate(observations):
            skips_before = len(session.skipped_turns)
            frames = load_frames(root, observation["frames"])
            remaining = None if timeout is None else timeout - report["inference_seconds"]
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Per-sample inference budget exhausted")
            call_start = time.monotonic()
            try:
                async with asyncio.timeout(remaining):
                    before_inputs=set(session.inputs)
                    await session.submit(
                        frames=frames,
                        text=observation["text"],
                        video_time=observation["video_time"],
                        request_id=f"batch-{index}",
                        end_of_stream=index == len(observations) - 1,
                    )
                    utterances = await settle(
                        session,
                        None if remaining is None else remaining - (time.monotonic() - call_start),
                        terminal_only=task in {'egoconv','egolongqa'},
                        source_input_ids=set(session.inputs)-before_inputs if observation['text'] is not None else None,
                    )
            finally:
                report["inference_seconds"] += time.monotonic() - call_start
            answer = "\n".join(utterances)
            skipped = session.skipped_turns[skips_before:]
            if task == "egoproactive" and observation["score_interval"] is not None:
                interval_utterances[observation["score_interval"]].extend(utterances)
            if observation["answer_index"] is not None:
                if task == "egolongqa":
                    if answer.strip() and (
                        answer.strip() not in "ABCD" or len(answer.strip()) != 1
                    ):
                        raise HarnessError(
                            "invalid_answer_format",
                            "LongQA requires one option letter; no guessed answer extraction",
                        )
                    prediction["mcq_answer"] = answer.strip()
                elif task == "egoproactive":
                    interval_speech = interval_utterances[observation["answer_index"]]
                    prediction["answers"].append(
                        "$interrupt$" + "\n".join(interval_speech)
                        if interval_speech
                        else "$silent$"
                    )
                else:
                    prediction["answers"].append(answer)
            report["observations"].append(
                {
                    "index": index,
                    "video_time": observation["video_time"],
                    "frame_ids": [f.id for f in frames],
                    "frame_source_times": [f.video_time for f in frames],
                    "answer_index": observation["answer_index"],
                    "score_interval": observation["score_interval"],
                    "utterances": utterances,
                    "foreground_turns": session.turn_count,
                    "skipped_turn_ids": [row["turn_id"] for row in skipped],
                    "elapsed_seconds": time.monotonic() - call_start,
                }
            )
            save_progress()

        tail_start = time.monotonic()
        tail_base_turns = session.turn_count
        inference_before_tail = report['inference_seconds']
        remaining = None if timeout is None else timeout - inference_before_tail
        report['tool_tail'] = {'status': 'running', 'rounds': 0, 'utterances': []}

        async def persist_tail_delivery(reply):
            text = reply['result']['text']
            report['tool_tail']['utterances'].append(text)
            if task == 'egoproactive':
                last = len(row['video_intervals']) - 1
                interval_utterances[last].append(text)
                prediction['answers'][last] = '$interrupt$' + '\n'.join(interval_utterances[last])
            report['inference_seconds'] = inference_before_tail + time.monotonic() - tail_start
            save_progress()

        async def finish_round(remaining):
            report['tool_tail']['rounds'] = session.turn_count - tail_base_turns
            try:
                await settle(session, remaining,
                    terminal_only=task in {'egoconv', 'egolongqa'},
                    on_delivery=persist_tail_delivery)
            finally:
                report['inference_seconds'] = inference_before_tail + time.monotonic() - tail_start
                save_progress()

        try:
            result = await session.finish_stream(timeout=remaining, on_round=finish_round)
            report['tool_tail'].update(result)
        except Exception as exc:
            report['tool_tail'].update(status='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            report['inference_seconds'] = inference_before_tail + time.monotonic() - tail_start
            report['tool_tail']['elapsed_seconds'] = time.monotonic() - tail_start
            save_progress()
        report["status"] = "completed"
    except Exception as exc:
        report.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            error_code=getattr(exc, "code", "evaluation_error"),
        )
    finally:
        if session:
            report.update(
                **session.skip_report(),
                model_calls=session.model_calls,
                tool_errors=[
                    {
                        "id": j["id"],
                        "kind": j["kind"],
                        "error": j.get("error"),
                        "phase": "argument_validation"
                        if "error_details" in j
                        else "execution",
                        **(
                            {"error_details": j["error_details"]}
                            if "error_details" in j
                            else {}
                        ),
                    }
                    for j in session.jobs.values()
                    if j["status"] == "failed"
                ],
            )
            await session.close()
        if profile:
            profile.close()
        if own_foreground and foreground:
            await foreground.close()
        if own_workers and workers:
            await workers.close()
        report["wall_seconds"] = time.monotonic() - started
        dump(directory / "prediction.json", prediction)
        dump(directory / "report.json", report)
    return prediction, report


def official_scores(sources, task, rows, predictions):
    path = Path(sources["official_evaluator"])
    spec = importlib.util.spec_from_file_location("wearable_official_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if task == "egoproactive":
        scores = module.score_proactive(rows, predictions)
    elif task == "egolongqa":
        scores = module.evaluate_longqa(rows, predictions)
    else:
        scores = module.evaluate_convqa(rows, predictions, run_llm_judge=False)
    return {
        "official_evaluator": str(path),
        "evaluator_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "llm_judge": "not_run" if task == "egoconv" else "not_applicable",
        "scores": scores,
    }


async def run(args, settings, sources):
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(args.concurrency)
    task_reports = {}

    async def run_benchmark(task):
        rows = read_jsonl(annotation_path(sources, task))
        if args.video:
            rows = [r for r in rows if r["video_path"] in args.video]
        if args.selection == "shortest":

            def size(row):
                try:
                    _, manifest = cache_path(sources, task, row)
                    return len(json.loads(manifest.read_text()))
                except FileNotFoundError:
                    return float("inf")

            rows.sort(key=size)
        if args.max_samples:
            rows = rows[: args.max_samples]
        if not rows:
            raise ValueError(f"No samples selected for {task}")
        cfg = resolve_settings(
            settings,
            benchmark=task,
            visual_memory=args.visual_memory,
            profile_memory=args.profile_memory,
            input_buffer_frames=args.input_buffer_frames,
        )
        if args.sample_fps is not None:
            cfg["sampling"] = {"fps": sampling_rate(args.sample_fps)}
        dump(
            destination / task / "selection.json",
            {
                "videos": [r["video_path"] for r in rows],
                "selection": args.selection,
                "representative": args.selection == "annotation-order"
                and len(rows) == 700,
            },
        )

        async def one(row):
            async with semaphore:
                result = await run_case(
                    task,
                    row,
                    cfg,
                    sources,
                    destination / task / Path(row["video_path"]).stem,
                    timeout=args.sample_timeout,
                )
                print(
                    json.dumps(
                        {
                            "task": task,
                            "video": row["video_path"],
                            "status": result[1]["status"],
                            "seconds": round(result[1]["wall_seconds"], 2),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                return result

        results = await asyncio.gather(*(one(row) for row in rows))
        predictions, reports = map(list, zip(*results))
        (destination / task / "predictions.jsonl").write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions)
        )
        task_reports[task] = {
            "samples": len(rows),
            "completed": sum(r["status"] == "completed" for r in reports),
            "failed": sum(r["status"] != "completed" for r in reports),
        }
        try:
            score = official_scores(sources, task, rows, predictions)
            dump(destination / task / "scores.json", score)
        except Exception as exc:
            dump(
                destination / task / "scoring_error.json",
                {"error": f"{type(exc).__name__}: {exc}"},
            )
        dump(
            destination / "summary.json",
            {
                "foreground": settings["foreground"]["model"],
                "task_reports": task_reports,
                "local_gpu_services_started": False,
            },
        )

    await asyncio.gather(
        *(
            run_benchmark(task)
            for task in (TASKS if args.task == "all" else [args.task])
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "prepare-missing", "run"))
    parser.add_argument(
        "--sources",
        default=str(Path(__file__).with_name("wearable.sources.local.json")),
    )
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.local.json"))
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument(
        "--max-samples", type=int, default=0, help="0 means all selected samples"
    )
    parser.add_argument("--video", action="append")
    parser.add_argument(
        "--selection",
        choices=("annotation-order", "shortest"),
        default="annotation-order",
    )
    add_input_buffer_argument(parser, wearable=True)
    parser.add_argument(
        "--sample-fps",
        type=float,
        help="Whole-video sampling frequency (config sampling.fps, default 1). Independent of buffer size.",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--sample-timeout", type=sample_timeout, default=300,
                        help="Per-session inference budget in seconds; 'none' disables the aggregate deadline.")
    parser.add_argument("--visual-memory", choices=("on", "off"))
    parser.add_argument("--profile-memory", choices=("on", "off"))
    args = parser.parse_args()
    if (
        args.concurrency < 1
        or args.max_samples < 0
        or (args.input_buffer_frames is not None and args.input_buffer_frames < 1)
        or (args.sample_timeout is not None and args.sample_timeout <= 0)
        or (
            args.sample_fps is not None
            and (not math.isfinite(args.sample_fps) or args.sample_fps <= 0)
        )
    ):
        parser.error(
            "Require positive budgets/concurrency/frame batch and nonnegative max-samples"
        )
    sources = json.loads(Path(args.sources).read_text())
    if args.command == "inventory":
        report = inventory(sources, sample_fps=args.sample_fps or 1.0)
        dump(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == "prepare-missing":
        print(
            json.dumps(
                prepare_missing(
                    sources, args.output, sample_fps=args.sample_fps or 1.0
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        asyncio.run(run(args, json.loads(Path(args.config).read_text()), sources))


if __name__ == "__main__":
    main()

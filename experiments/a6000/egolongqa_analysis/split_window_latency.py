"""Measure a real window transition on the A6000 using saved EgoLongQA frames."""

import argparse
import asyncio
import base64
import copy
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
import tarfile
import time


HERE = Path(__file__).resolve().parent
OLD_RUN = Path("/mnt/lc_share/czj/runs/egolongqa-qwen38-27b-all700-20261120")
EIGHT_FRAME_RUN = OLD_RUN.parent / "egolongqa-split-window-latency-d04f_gb6"
SERVER_PYTHON = "/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python"
MODEL = "qwen3.8-27b"
TRIALS = [(183, 18136, True), (214, 18137, True), (183, 18138, False)]


def log(kind, **fields):
    print(json.dumps({"kind": kind, **fields}), flush=True)


def source_frames(case, count):
    from streaming_agent.types import Frame

    case_dir = OLD_RUN / "cases" / f"{case:05}"
    result = json.loads((case_dir / "result.json").read_text())
    allowed = OLD_RUN.parent / "egolongqa-qwen38-27b-first100-20261119" / "cases" / f"{case:05}"
    directory = Path(result["directory"]).resolve()
    assert directory.is_relative_to(case_dir) or directory.is_relative_to(allowed)
    trace = directory / "trace"
    frames = []
    with (trace / "events.jsonl").open("rb") as stream:
        for line in stream:
            if b'"event": "frame_observed"' not in line[:200]:
                continue
            row = json.loads(line)["frame"]
            asset = row.pop("image")
            digest = asset["sha256"]
            assert re.fullmatch("[0-9a-f]{64}", digest)
            assert asset["asset"] == f"assets/{digest}"
            assert asset["mime_type"] in {"image/jpeg", "image/png", "image/webp"}
            data = (trace / asset["asset"]).read_bytes()
            assert sha256(data).hexdigest() == digest
            row["image"] = f"data:{asset['mime_type']};base64," + base64.b64encode(data).decode()
            frames.append(Frame(**row))
            if len(frames) == count:
                break
    assert len(frames) == count
    return frames


def seconds(start, end):
    return round(end["monotonic"] - start["monotonic"], 3)


def foreground_timings(events, budget, batch):
    calls, committed, observed, usage = {}, {}, [], {}
    retries = 0
    for row in events:
        kind = row["event"]
        turn = row.get("turn_id")
        if kind == "foreground_request":
            calls.setdefault(turn, row)
        elif kind == "foreground_usage":
            usage[turn] = row["usage"]
        elif kind == "memory_frames_pending":
            committed[turn] = row
        elif kind == "frame_observed":
            observed.append(row)
        elif kind == "protocol_error":
            retries += 1
    turns = [f"r{i}" for i in range(1, budget // batch + 1)]
    intervals = [seconds(calls[turn], committed[turn]) for turn in turns]
    assert all(len(committed[turn]["frame_ids"]) == batch for turn in turns)
    assert len({fid for turn in turns for fid in committed[turn]["frame_ids"]}) == budget
    wall = seconds(observed[0], committed[turns[-1]])
    assert wall > 0
    last_usage = usage.get(turns[-1], {})
    return {
        "turns": len(turns), "frames": budget, "window_wall_seconds": wall,
        "frames_per_second": round(budget / wall, 3),
        "p50_seconds": round(median(intervals), 3),
        "p95_seconds": sorted(intervals)[ceil(0.95 * len(intervals)) - 1],
        "boundary_seconds": intervals[-1], "protocol_retries": retries,
        "boundary_prompt_tokens": last_usage.get("prompt_tokens"),
        "boundary_completion_tokens": last_usage.get("completion_tokens"),
        "turn_seconds": intervals,
    }


def summarize(events, split, budget, batch):
    def event(kind, *, required=True, **fields):
        result = next((row for row in events if row["event"] == kind and
                       all(row.get(k) == v for k, v in fields.items())), None)
        if result is None and required:
            raise ValueError(f"Missing event {kind} {fields}")
        return result

    def requests(stage, turn):
        entries = [row for row in events if row["event"] == stage and row["turn_id"] == turn]
        responses = [row for row in events if row["event"] == "memory_usage" and row["turn_id"] == turn]
        return {
            "attempts": len(entries),
            "usage": [row["usage"] for row in responses],
        }

    rotations = [row for row in events if row["event"] == "context_rotated"]
    assert len(rotations) == 1, rotations
    rotation = rotations[0]
    window = rotation["turn_id"]
    requests_begin = event("memory_request", turn_id=window)
    begin = event("memory_handoff_started", turn_id=window) if split else requests_begin
    arrival = next(row for row in events if row["event"] == "frame_observed"
                   and row["frame"]["video_time"] > rotation["previous_cutoff"])
    next_foreground = event("foreground_request", turn_id=f"r{budget // batch + 1}")
    boundary_foreground = event("foreground_raw", turn_id=f"r{budget // batch}")
    next_foreground_end = event("foreground_raw", turn_id=next_foreground["turn_id"])
    result = {
        "boundary_frame_count": budget,
        "stage_to_rotation_seconds": seconds(begin, rotation),
        "stage_to_rotation_after_request_seconds": seconds(requests_begin, rotation),
        "next_window_wait_seconds": seconds(arrival, next_foreground),
        "boundary_response_to_rotation_seconds": seconds(boundary_foreground, rotation),
        "next_foreground_response_seconds": seconds(next_foreground, next_foreground_end),
        "success": rotation["semantic_coverage"],
        "stage": requests("memory_request", window),
        "foreground": foreground_timings(events, budget, batch),
    }
    if split:
        reply = event("memory_raw", required=False, turn_id=window)
        result["handoff_request_seconds"] = reply["elapsed_ms"] / 1000 if reply else None
        if not rotation["semantic_coverage"]:
            result["handoff_error"] = event("memory_window_failed", turn_id=window)["error"]
            return result
        queued = event("memory_archive_queued", turn_id=window)
        started = event("memory_archive_started", turn_id=window)
        finished = event("memory_archive_finished", turn_id=window)
        details = []
        for index, segment in enumerate(queued["segments"], 1):
            turn = f"{window}-a{index}"
            request = event("memory_archive_request", turn_id=turn)
            end = event("memory_archive_committed", required=False, turn_id=turn)
            if end is None:
                end = event("memory_archive_failed", turn_id=turn)
            frames = segment["frame_ids"]
            texts = request["messages"][-1]["content"]
            shown = [b["frame_id"] for b in texts if b["type"] == "image_url"]
            assert shown == frames and len(request["messages"]) == 2
            scope = json.loads(texts[0]["text"])["activity_scope"]
            details.append({
                "activity": segment["activity"], "frames": len(frames),
                "first_frame": frames[0], "last_frame": frames[-1], "time": scope["time"],
                "seconds": seconds(request, end),
                "success": end["event"] == "memory_archive_committed",
                **requests("memory_archive_request", turn),
            })
        assert sum(d["frames"] for d in details) == budget
        result.update(
            archive_total_seconds=seconds(queued, finished),
            archive_run_seconds=seconds(started, finished),
            next_foreground_started_before_archive_finished=next_foreground["seq"] < finished["seq"],
            next_foreground_returned_before_archive_finished=next_foreground_end["seq"] < finished["seq"],
            archive_completed=finished["completed"],
            archive_segments=details,
        )
    return result


async def trial(case, port, split, settings):
    from streaming_agent.agent_context import AgentConfig
    from streaming_agent.foreground import ForegroundClient
    from streaming_agent.runtime import Session
    from streaming_agent.wearable import settle
    from streaming_agent.workers import Workers

    label = f"EGO-{case:03}-{'split' if split else 'single'}"
    directory = Path.cwd() / label
    settings = copy.deepcopy(settings)
    settings["foreground"].update(
        base_url=f"http://127.0.0.1:{port}/v1", transport_attempts=3,
    )
    settings["runtime"].update(split_window_memory=split)
    config = AgentConfig(**settings["runtime"])
    budget, batch = config.context_frame_budget, config.input_buffer_frames
    frames = await asyncio.to_thread(source_frames, case, budget + batch)
    model = ForegroundClient(settings["foreground"])
    workers = Workers(settings, directory / "evidence")
    session = Session("sample", model, workers, directory / "trace", config)
    try:
        log("start", trial=label, port=port)
        started = time.monotonic()
        for offset in range(0, len(frames), batch):
            await asyncio.wait_for(session.submit(frames=frames[offset:offset + batch]), 300)
            await settle(session, 300)
            assert session.last_decision["status"] == "ok", session.last_decision
            if (offset + batch) % 16 == 0 or offset + batch == len(frames):
                log("progress", trial=label, frames=offset + batch,
                    seconds=round(time.monotonic() - started, 1))
        assert await session.wait_idle(timeout=300)
        report = summarize(list(session.trace.iter_events()), split, budget, batch)
        result = {"trial": label, "case": case, "split": split, "port": port, **report}
        log("trial_complete", **result)
        return result
    finally:
        await session.close()
        await workers.close()
        await model.close()


async def run_trials(batch, *, model=MODEL, port_override=None):
    import httpx
    from streaming_agent.settings import resolve_settings
    from streaming_agent.wearable import TASK_INSTRUCTIONS

    settings = resolve_settings(json.loads((OLD_RUN / "base-config.json").read_text()), benchmark="egolongqa")
    settings["foreground"].update(model=model, task_instructions=TASK_INSTRUCTIONS["egolongqa"])
    settings["runtime"]["input_buffer_frames"] = batch
    trials = TRIALS if batch == 8 else [trial for trial in TRIALS if trial[2]]
    if port_override is not None:
        trials = [(case, port_override, split) for case, _, split in trials]
    async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
        for port in sorted({port for _, port, _ in trials}):
            url = f"http://127.0.0.1:{port}"
            models = (await client.get(url + "/v1/models")).raise_for_status().json()
            assert model in {entry["id"] for entry in models["data"]}
            metrics = (await client.get(url + "/metrics")).raise_for_status().text
            for metric in ("running", "waiting"):
                counts = re.findall(rf"^vllm:num_requests_{metric}\{{[^\n]*\}} (\S+)$", metrics, re.M)
                assert counts and all(float(value) == 0 for value in counts), f"Replica {port} is busy"
    if port_override is None:
        results = await asyncio.gather(*(trial(*spec, settings) for spec in trials), return_exceptions=True)
    else:
        results = []
        for spec in trials:
            try:
                results.append(await trial(*spec, settings))
            except Exception as error:
                results.append(error)
                log("trial_failed", trial=spec[0], error=str(error))
    report = {
        "directory": str(Path.cwd()), "model": model, "fps": settings["sampling"]["fps"],
        "frame_batch": settings["runtime"]["input_buffer_frames"], "sessions_per_replica": 1,
        "embedding_enabled": bool(settings.get("embedding")),
        "results": [result for result in results if isinstance(result, dict)],
        "errors": [f"{spec}: {result!r}" for spec, result in zip(trials, results)
                   if isinstance(result, BaseException)],
    }
    if batch == 1:
        baseline = {}
        for case, _, _ in trials:
            path = EIGHT_FRAME_RUN / f"EGO-{case:03}-split" / "trace/events.jsonl"
            with path.open(encoding="utf-8") as stream:
                baseline[str(case)] = summarize([json.loads(line) for line in stream], True, 128, 8)
        report["eight_frame_baseline"] = {"directory": str(EIGHT_FRAME_RUN), "model": MODEL, "results": baseline}
    Path("latency.json").write_text(json.dumps(report, indent=2) + "\n")
    log("report", **report)
    return bool(report["errors"])


STAGE = r"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

root = '/mnt/lc_share/czj/runs'
directory = Path(tempfile.mkdtemp(prefix='egolongqa-split-window-latency-', dir=root))
print(json.dumps({'kind': 'staged', 'directory': str(directory)}), flush=True)
scripts = {'split_window_latency.py', 'run_qwen35_latency.py'}
with tarfile.open(fileobj=sys.stdin.buffer, mode='r|gz') as bundle:
    for item in bundle:
        path = Path(item.name)
        assert (item.isfile() and not path.is_absolute() and '..' not in path.parts
                and (path.parts[0] == 'streaming_agent' or str(path) in scripts))
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bundle.extractfile(item).read())
os.chdir(directory)
suite = ('streaming_agent.tests.test_window_memory', 'streaming_agent.tests.test_end_of_stream',
         'streaming_agent.tests.test_checkpoints', 'streaming_agent.tests.test_conditional_memory_prompt')
subprocess.run([sys.executable, '-B', '-m', 'unittest', *suite], check=True)
batch, program = sys.argv[1:]
assert program in scripts
args = [sys.executable, '-B', '-u', program]
if program == 'split_window_latency.py':
    args += ['--server', '--frame-batch', batch]
os.execv(sys.executable, args)
"""


def launch(batch, *, qwen35=False):
    from originals import SSH

    source = HERE.parents[2]
    if not (source / "streaming_agent/runtime.py").is_file():
        raise FileNotFoundError(f"Missing harness source in {source}")
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for path in (source / "streaming_agent").rglob("*"):
            if path.is_file() and path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
                bundle.add(path, arcname=path.relative_to(source).as_posix())
        bundle.add(__file__, arcname="split_window_latency.py")
        if qwen35:
            bundle.add(HERE / "run_qwen35_latency.py", arcname="run_qwen35_latency.py")
    program = "run_qwen35_latency.py" if qwen35 else "split_window_latency.py"
    command = [*SSH, f"{SERVER_PYTHON} -B -u -c " + shlex.quote(STAGE) + f" {batch} {program}"]
    filename = "split-window-latency.json" if batch == 8 else "single-frame-batch-latency.json"
    if qwen35:
        filename = "single-frame-batch-qwen35-9b-latency.json"
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            process.stdin.write(buffer.getbuffer())
        finally:
            process.stdin.close()
        for line in process.stdout:
            print(line.decode().strip(), flush=True)
            row = json.loads(line)
            if row["kind"] == "report":
                destination = HERE / "failure-audit/full" / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-batch", type=int, choices=(1, 8), default=8)
    parser.add_argument("--qwen35", action="store_true", help="Use the idle third card pair for a temporary single-GPU 9B test")
    parser.add_argument("--server", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.qwen35 and options.frame_batch != 1:
        parser.error("--qwen35 requires --frame-batch 1")
    raise SystemExit(asyncio.run(run_trials(options.frame_batch)) if options.server else
                     launch(options.frame_batch, qwen35=options.qwen35))

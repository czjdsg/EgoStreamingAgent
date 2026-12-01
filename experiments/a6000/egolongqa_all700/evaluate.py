"""Evaluate all EgoLongQA validation rows with the first run and the same 27B pool."""

import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys

import cv2
import httpx


ROOT = Path(__file__).resolve().parent
SHARE = Path("/mnt/lc_share/czj")
DATA = SHARE / "benchmarks/EgoLongQA"
ANNO = DATA / "egolongqa/wearable_ai_2026_egolongqa_val_700.jsonl"
VIDEOS = DATA / "egolongqa/val"
CACHE = SHARE / "cache/egolongqa-1fps"
PREVIOUS = SHARE / "runs/qwen38-27b-paired-a6000-20261119T042737Z"
PORTS = (18136, 18137, 18138)
SLOTS = 4
SAMPLES = 700
FIRST_RUN = ROOT.parent / "egolongqa-qwen38-27b-first100-20261119"
MODEL = "qwen3.8-27b"
EMBEDDING = "qwen3-embedding-8b"
TASK = "egolongqa"
FPS = 1.0
BENCHMARK_REVISION = "foreground-async-window-review-speech-repair-20261118"

sys.path.insert(0, str(ROOT / "harness_snapshot"))
from streaming_agent.agent_protocol import PROMPT_REVISION
from streaming_agent.settings import resolve_settings
from streaming_agent.video_sampling import prepare_video
from streaming_agent.wearable import official_scores, read_jsonl, run_case, validate_row


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def save_lines(path, rows):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temp.replace(path)


def is_ready(row):
    path = VIDEOS / row["video_path"]
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("rb") as video:
            return b"ftyp" in video.read(64)
    except FileNotFoundError:
        return False


def load_bridge():
    spec = importlib.util.spec_from_file_location("paired_benchmark_bridge", PREVIOUS / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.EMBEDDING == EMBEDDING and module.EMBEDDING_URL == "http://127.0.0.1:18112/v1/embeddings"
    return module.embedding_bridge


async def models_ready(client):
    for port in PORTS:
        response = await client.get(f"http://127.0.0.1:{port}/v1/models")
        response.raise_for_status()
        if not any(item.get("id") == MODEL and item.get("max_model_len") == 262144
                   for item in response.json().get("data", [])):
            raise RuntimeError(f"Unexpected model service at {port}")


def retrieval_summary(directory):
    trace = directory / "trace/events.jsonl"
    if not trace.is_file():
        return {}
    metrics = Counter()
    with trace.open() as records:
        for line in records:
            if not any(label in line for label in ('"memory_turn_committed"', '"memory_retrieve"', '"context_rotated"')):
                continue
            event = json.loads(line)
            if event["event"] == "context_rotated":
                metrics["rotations"] += 1
            if event["event"] == "memory_turn_committed" and event.get("records"):
                metrics["writes"] += 1
            if event["event"] == "worker_result" and event.get("module") == "memory_retrieve":
                metrics["retrievals"] += 1
                metrics["retrievals_after_write"] += bool(metrics["writes"])
                metrics["retrievals_with_results"] += bool(event["result"].get("total_matches"))
    return dict(metrics)


async def benchmark():
    verified = read(DATA / "download-status.json")
    assert sha256(ANNO.read_bytes()).hexdigest() == verified["annotation_sha256"]
    assert PROMPT_REVISION == BENCHMARK_REVISION
    all_items = read_jsonl(ANNO)
    assert len(all_items) == len({row["video_path"] for row in all_items}) == 700
    for row in all_items:
        validate_row(TASK, row)
    state = {"pid": os.getpid(), "phase": "preparing", "total": SAMPLES, "sample_fps": FPS,
             "model": MODEL, "revision": PROMPT_REVISION, "dataset_revision": verified["revision"],
             "ports": PORTS, "slots_per_port": SLOTS, "context_frame_budget": 128,
             "frame_batch": 8, "sample_timeout": None, "download_complete": 0}
    prep = {}
    prepared = {}
    results = {}
    active = {}
    embedding_calls = Counter()
    extraction_limit = asyncio.Semaphore(6)
    stop = ROOT / "STOP"
    sources = read(ROOT / "sources.json")
    settings = read(ROOT / "base-config.json")
    assert settings["runtime"]["context_frame_budget"] == 128 and settings["runtime"]["memory_on_rotation"]
    assert settings["runtime"]["input_buffer_frames"] == 8 and settings["sampling"]["fps"] == FPS
    cv2.setNumThreads(2)

    def publish(phase=None):
        if phase:
            state["phase"] = phase
        progress = []
        for entry in active.values():
            item = dict(entry)
            path = Path(item["directory"]) / "progress.json"
            if path.is_file():
                run = read(path)
                item["observations_done"] = len(run.get("observations", []))
                item["expected_observations"] = run.get("expected_observations")
            progress.append(item)
        state.update(updated_at=datetime.now(timezone.utc).isoformat(), prepared=len(prepared),
                     prepared_failures=sum(isinstance(row, str) for row in prepared.values()),
                     completed=sum(row["status"] == "completed" for row in results.values()),
                     failed=sum(row["status"] != "completed" for row in results.values()),
                     answered=sum(bool(row["prediction"]["mcq_answer"]) for row in results.values()),
                     embedding=dict(embedding_calls), active=progress,
                     queued=SAMPLES - len(results) - len(progress) - state["first_run_active"])
        save(ROOT / "status.json", state)

    async def prepare(index):
        while not is_ready(all_items[index]):
            if stop.exists():
                return None
            await asyncio.sleep(15)
        async with extraction_limit:
            try:
                item = await asyncio.to_thread(prepare_video, sources, TASK, all_items[index], CACHE, FPS)
            except Exception as error:
                item = f"{type(error).__name__}: {error}"
            prepared[index] = item
            return item

    async def heartbeat():
        while True:
            state["download_complete"] = read(DATA / "download-status.json")["completed"]
            publish()
            await asyncio.sleep(15)

    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.touch)

    def result_path(i):
        return ROOT / "cases" / f"{i:05d}" / "result.json"

    def read_result(path, i):
        result = read(path)
        assert result["index"] == i and result["prediction"]["video_path"] == all_items[i]["video_path"]
        return result

    selected = read(ROOT / "selection.json")["indices"]
    assert selected == list(range(len(all_items)))
    first_indices = read(FIRST_RUN / "selection.json")["indices"]
    assert len(first_indices) == len(set(first_indices)) == 100
    for i in selected:
        path = result_path(i)
        if path.is_file():
            results[i] = read_result(path, i)

    first_set = set(first_indices)
    for i in selected:
        if i not in first_set and i not in results:
            prep[i] = asyncio.create_task(prepare(i))

    def snapshot_first_run(copy_to_current):
        for i in first_indices:
            source = FIRST_RUN / "cases" / f"{i:05d}" / "result.json"
            if source.is_file() and not result_path(i).is_file():
                result = read_result(source, i)
                if copy_to_current:
                    target = result_path(i)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    save(target, result)
                results[i] = result

    state.update(first_run=str(FIRST_RUN), first_run_active=0,
                 download_complete=verified["completed"])
    bridge_factory = load_bridge()
    heartbeat_job = asyncio.create_task(heartbeat())
    try:
        with (FIRST_RUN / "run.lock").open("r") as first_lock:
            while not stop.exists():
                try:
                    fcntl.flock(first_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    snapshot_first_run(copy_to_current=False)
                    previous = read(FIRST_RUN / "status.json")
                    state["first_run_active"] = min(len(previous["active"]), 100 - len(first_set & results.keys()))
                    publish("queued_after_first100")
                    await asyncio.sleep(8)
                else:
                    snapshot_first_run(copy_to_current=True)
                    break
            else:
                publish("paused")
                return

        state["first_run_active"] = 0
        state["reused_from_first100"] = sum(i in results and
            (FIRST_RUN / "cases" / f"{i:05d}" / "result.json").is_file() for i in first_indices)
        pending = [i for i in selected if i not in results]
        for i in pending:
            if i not in prep:
                prep[i] = asyncio.create_task(prepare(i))
        ready = {i for i in pending if is_ready(all_items[i])}
        priority = sorted(pending, key=lambda i: (i not in ready, not prep[i].done()))
        queue = iter(priority)
        publish("starting_evaluation")
        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10), trust_env=False) as client:
            await models_ready(client)
            bridge, embedding_url = await bridge_factory(client, embedding_calls)
            try:
                probe = await client.post(embedding_url + "/embeddings", json={"model": EMBEDDING, "messages": [[
                    {"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
                    {"role": "user", "content": [{"type": "text", "text": "I placed a cup on a table."}]},
                ]]})
                probe.raise_for_status()
                assert len(probe.json()["data"][0]["embedding"]) == 4096
                configs = {}
                for port in PORTS:
                    cfg = resolve_settings(settings, benchmark=TASK)
                    cfg["foreground"].update(base_url=f"http://127.0.0.1:{port}/v1", model=MODEL, transport_attempts=3)
                    cfg["embedding"] = {"base_url": embedding_url, "model": EMBEDDING}
                    cfg["max_sessions"] = SLOTS
                    configs[port] = cfg
                    save(ROOT / f"config-{port}.json", cfg)

                async def lane(port, slot):
                    while not stop.exists():
                        index = next(queue, None)
                        if index is None:
                            return
                        row = all_items[index]
                        home = result_path(index).parent
                        home.mkdir(parents=True, exist_ok=True)
                        number = 1 + len(list(home.glob("attempt-*")))
                        directory = home / f"attempt-{number:03d}"
                        entry = {"index": index, "port": port, "slot": slot, "stage": "frames",
                                 "directory": str(directory)}
                        active[(port, slot)] = entry
                        prepared_item = await prep[index]
                        if prepared_item is None:
                            active.pop((port, slot))
                            return
                        prediction = {"video_path": row["video_path"], "mcq_answer": ""}
                        if isinstance(prepared_item, str):
                            report = {"status": "failed", "error_code": "frame_preparation", "error": prepared_item}
                        else:
                            entry["stage"] = "inference"
                            entry.update(frames=prepared_item["frames"], duration=prepared_item["duration"])
                            publish()
                            try:
                                prediction, report = await run_case(TASK, row, configs[port], sources,
                                                                    directory, timeout=None)
                            except Exception as error:
                                report = {"status": "failed", "error_code": "runtime_error",
                                          "error": f"{type(error).__name__}: {error}"}
                        result = {**entry, **{key: report.get(key) for key in
                                  ("status", "error_code", "error", "inference_seconds")}, "prediction": prediction,
                                  "memory": retrieval_summary(directory)}
                        save(result_path(index), result)
                        results[index] = result
                        active.pop((port, slot))
                        publish()

                publish("evaluation")
                await asyncio.gather(*(lane(port, slot) for port in PORTS for slot in range(SLOTS)))
            finally:
                await bridge.cleanup()

        if len(results) != len(selected):
            publish("paused")
            return
        predictions = [results[i]["prediction"] for i in selected]
        save_lines(ROOT / "predictions.jsonl", predictions)
        publish("scoring")
        scores = await asyncio.to_thread(official_scores, sources, TASK, [all_items[i] for i in selected], predictions)
        save(ROOT / "scores.json", scores)
        publish("complete")
    finally:
        heartbeat_job.cancel()
        for job in prep.values():
            if not job.done():
                job.cancel()
        await asyncio.gather(heartbeat_job, *prep.values(), return_exceptions=True)


if __name__ == "__main__":
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            asyncio.run(benchmark())
        except Exception as error:
            save(ROOT / "fatal.json", {"error": f"{type(error).__name__}: {error}"})
            raise

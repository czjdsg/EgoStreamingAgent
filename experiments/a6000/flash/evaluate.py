"""Evaluate IPIBench and EgoProactive through one 12-slot Flash pool."""

import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
from itertools import zip_longest
import json
import os
from pathlib import Path
import signal
import sys
import time

from aiohttp import web
import httpx


ROOT = Path(__file__).resolve().parent
PORTS = (18096, 18097, 18098)
SLOTS_PER_SERVICE = 4
FLASH = "qwen3.8-flash-next-unsloth-q8_0"
EMBEDDING = "qwen3-embedding-8b"
EMBEDDING_URL = "http://127.0.0.1:18112/v1/embeddings"
BENCHES = ("ipibench", "egoproactive")
STOP = ROOT / "STOP"

sys.path.insert(0, str(ROOT / "harness_snapshot"))
from streaming_agent.agent_protocol import PROMPT_REVISION
from streaming_agent.ipibench import run_item
from streaming_agent.ipibench_scoring import evaluate_window_hits
from streaming_agent.settings import resolve_settings
from streaming_agent.wearable import cache_path, official_scores, read_jsonl, run_case


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def emit(event, **fields):
    print(json.dumps({"at": now(), "event": event, **fields}, ensure_ascii=False), flush=True)


async def embedding_bridge(client, counters):
    """Translate the harness's two text messages to the deployed input API."""
    async def embed(request):
        try:
            body = await request.json()
            if body.get("model") != EMBEDDING:
                raise ValueError("Unexpected embedding model")
            inputs = []
            for system, user in body["messages"]:
                blocks = user["content"]
                if system["role"] != "system" or user["role"] != "user" or any(
                    block["type"] != "text" for block in blocks
                ):
                    raise ValueError("Expected text-only embedding messages")
                instruction = " ".join(block["text"] for block in system["content"])
                text = "\n".join(block["text"] for block in blocks)
                inputs.append(text if instruction == "Represent the user's input."
                              else f"Instruct: {instruction}\nQuery: {text}")
        except (KeyError, ValueError, TypeError) as exc:
            counters["bad_request"] += 1
            raise web.HTTPBadRequest(text=str(exc)) from exc
        counters["requested"] += 1
        try:
            response = await client.post(EMBEDDING_URL, json={
                "model": EMBEDDING, "input": inputs, "encoding_format": "float",
            })
        except httpx.TransportError as exc:
            counters["transport_error"] += 1
            raise web.HTTPBadGateway(text=type(exc).__name__) from exc
        counters["success" if response.is_success else "upstream_error"] += 1
        return web.Response(body=response.content, status=response.status_code, content_type="application/json")

    app = web.Application()
    app.router.add_post("/v1/embeddings", embed)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host, port = runner.addresses[0][:2]
    return runner, f"http://{host}:{port}/v1"


def combine(first, second):
    return [item for pair in zip_longest(first, second) for item in pair if item is not None]


def setup():
    sources = load(ROOT / "egoproactive/sources.json")
    items = {"ipibench": load(ROOT / "ipibench/selected.json"),
             "egoproactive": read_jsonl(ROOT / "egoproactive/selected.jsonl")}
    assert [len(items[bench]) for bench in BENCHES] == [3738, 700]
    assert len({i["id"] for i in items["ipibench"]}) == 3738
    assert len({i["video_path"] for i in items["egoproactive"]}) == 700
    if PROMPT_REVISION != "foreground-async-window-review-speech-repair-20261118":
        raise ValueError(f"Unexpected harness prompt revision: {PROMPT_REVISION}")
    ipi_candidates = sorted(range(len(items["ipibench"])), key=lambda index:
                            items["ipibench"][index]["annotation"]["video_ed"]
                            - items["ipibench"][index]["annotation"]["video_st"])
    ego_sizes = []
    for row in items["egoproactive"]:
        _, manifest = cache_path(sources, "egoproactive", row, sample_fps=1.0)
        ego_sizes.append(len(load(manifest)))
    ego_candidates = sorted(range(len(ego_sizes)), key=ego_sizes.__getitem__)
    pilot = combine([("ipibench", i) for i in ipi_candidates[:6]],
                    [("egoproactive", i) for i in ego_candidates[:6]])
    queue = combine([("ipibench", i) for i in range(len(items["ipibench"]))],
                    [("egoproactive", i) for i in range(len(items["egoproactive"]))])
    return items, sources, pilot, queue


def folder(bench, index):
    return ROOT / bench / "cases" / f"{index:05d}"


def score(bench, items, sources, results):
    output = ROOT / bench
    predictions = []
    for index, item in enumerate(items):
        result = results[(bench, index)]
        if result["status"] == "completed":
            predictions.append(load(Path(result["directory"]) / "prediction.json"))
        elif bench == "ipibench":
            predictions.append({"id": item["id"], "task": item["task"], "events": [], "question_input_ids": {}})
        else:
            predictions.append({"video_path": item["video_path"], "answers": []})
    path = output / "predictions.jsonl"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    temp.replace(path)
    if bench == "egoproactive":
        saved = official_scores(sources, bench, items, predictions)
    else:
        groups = defaultdict(list)
        for item in items:
            groups[(item["group"], item["task"])].append(item)
        by_id = {p["id"]: p for p in predictions}
        tasks = {
            task: evaluate_window_hits(selected, by_id, output / "official/Evaluate",
                                       output / "scores" / group / task)
            for (group, task), selected in groups.items()
        }
        saved = {
            "primary_metric": "any_valid_delivered_response_in_original_window",
            "window_radius_seconds": 1.0, "tasks": tasks,
            "overall_macro": sum(task["score"] for task in tasks.values()) / len(tasks),
            "target_hits": sum(task["target_hits"] for task in tasks.values()),
            "target_count": sum(task["target_count"] for task in tasks.values()),
        }
    write(output / "scores.json", saved)
    emit("scored", benchmark=bench, cases=len(items), path=str(output / "scores.json"))


async def run():
    started = time.monotonic()
    items, sources, pilot, queue = setup()
    results, active, embedding_calls = {}, {}, Counter()
    for bench, index in queue:
        path = folder(bench, index) / "result.json"
        if path.is_file():
            results[bench, index] = load(path)
    phase = "preflight"

    def publish(status):
        counts = {bench: Counter() for bench in BENCHES}
        for (bench, _), result in results.items():
            counts[bench][result["status"]] += 1
        progress = []
        for item in active.values():
            state = dict(item)
            path = Path(state["directory"]) / "progress.json"
            if path.is_file():
                report = load(path)
                state["observations_done"] = report.get("observations_done", len(report.get("observations", [])))
                state["expected_observations"] = report.get("expected_observations")
            progress.append(state)
        write(ROOT / "status.json", {
            "status": status, "phase": phase, "pid": os.getpid(), "updated_at": now(),
            "elapsed_seconds": round(time.monotonic() - started, 2), "revision": PROMPT_REVISION,
            "services": {port: sum(entry["port"] == port for entry in active.values()) for port in PORTS},
            "slots_per_service": SLOTS_PER_SERVICE, "embedding": dict(embedding_calls), "active": progress,
            "benchmarks": {bench: {
                "total": len(items[bench]), "completed": counts[bench]["completed"],
                "failed": counts[bench]["failed"],
            } for bench in BENCHES},
        })

    def stop():
        STOP.touch()

    for signum in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(signum, stop)
    publish("starting")
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10), trust_env=False) as client:
        ready = await asyncio.gather(*(client.get(f"http://127.0.0.1:{port}/health") for port in PORTS))
        for response in ready:
            response.raise_for_status()
            if response.json().get("model") != FLASH or not response.json().get("images"):
                raise RuntimeError(f"Unexpected Flash service at {response.url}")
        bridge, embedding_base = await embedding_bridge(client, embedding_calls)
        try:
            probe = await client.post(embedding_base + "/embeddings", json={
                "model": EMBEDDING,
                "messages": [[
                    {"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
                    {"role": "user", "content": [{"type": "text", "text": "I place a cup on the counter."}]},
                ]],
            })
            probe.raise_for_status()
            if len(probe.json()["data"][0]["embedding"]) != 4096:
                raise ValueError("Expected a 4,096-dimensional embedding")
        except Exception:
            await bridge.cleanup()
            raise
        configs = {}
        for bench in BENCHES:
            config = load(ROOT / bench / "base-config.json")
            for port in PORTS:
                settings = resolve_settings(config, benchmark="egoproactive" if bench == "egoproactive" else None)
                settings["foreground"].update(base_url=f"http://127.0.0.1:{port}/v1",
                                              model=FLASH, transport_attempts=3)
                settings["embedding"] = {"base_url": embedding_base, "model": EMBEDDING}
                settings["max_sessions"] = SLOTS_PER_SERVICE
                configs[bench, port] = settings
                write(ROOT / bench / f"config-{port}.json", settings)

        async def evaluate(entry, port, slot):
            bench, index = entry
            key = (port, slot)
            if entry in results:
                return
            item = items[bench][index]
            path = folder(bench, index)
            path.mkdir(parents=True, exist_ok=True)
            previous = sorted(path.glob("attempt-*"))
            directory = path / f"attempt-{len(previous) + 1:03d}"
            active[key] = {
                "benchmark": bench, "index": index, "port": port, "slot": slot,
                "directory": str(directory), "started_at": now(),
            }
            publish("running")
            emit("start_case", **active[key])
            try:
                if bench == "ipibench":
                    annotation = item["annotation"]
                    sample = {field: item[field] for field in ("id", "official_id", "group", "task", "image_directory")}
                    sample["annotation"] = {field: annotation[field]
                                            for field in ("id", "task", "video_st", "video_ed", "question")}
                    checkpoint = previous[-1] / "checkpoints/latest.json" if previous else None
                    prediction, report = await run_item(sample, configs[bench, port], directory, timeout=None,
                                                        stop_file=STOP, resume_from=checkpoint if checkpoint and checkpoint.exists() else None)
                    valid = (report["status"] == "completed"
                             and report["observations_done"] == report["expected_observations"])
                else:
                    sample = {field: item[field] for field in ("video_path", "query", "video_intervals")}
                    prediction, report = await run_case(bench, sample, configs[bench, port], sources, directory,
                                                        timeout=None)
                    valid = (report["status"] == "completed"
                             and len(prediction["answers"]) == len(item["video_intervals"]))
                if report["status"] in {"paused", "interrupted"}:
                    return
                result = {
                    "status": "completed" if valid else "failed", "benchmark": bench, "index": index,
                    "directory": str(directory), "port": port, "slot": slot,
                    "inference_seconds": report.get("inference_seconds"), "model_calls": report.get("model_calls"),
                    "error_code": report.get("error_code"), "error": report.get("error"),
                }
                write(path / "result.json", result)
                results[entry] = result
                emit("finish_case", **result)
            finally:
                active.pop(key)
                publish("running")

        async def heartbeat():
            while True:
                publish("running")
                await asyncio.sleep(15)

        async def work(entries, port, slot):
            for entry in entries:
                if STOP.exists():
                    break
                await evaluate(entry, port, slot)

        monitor = asyncio.create_task(heartbeat())
        try:
            slots = [(port, slot) for slot in range(SLOTS_PER_SERVICE) for port in PORTS]
            await asyncio.gather(*(work([entry], port, slot) for entry, (port, slot) in zip(pilot, slots, strict=True)))
            if STOP.exists():
                publish("paused")
                return
            good = [results[key] for key in pilot if results[key]["status"] == "completed"]
            if {r["port"] for r in good} != set(PORTS) or {r["benchmark"] for r in good} != set(BENCHES):
                publish("preflight_failed")
                return
            emit("preflight_passed", completed=len(good), tested=len(pilot), embedding=dict(embedding_calls))
            phase = "evaluation"
            remaining = iter(item for item in queue if item not in results)
            await asyncio.gather(*(work(remaining, port, slot) for port, slot in slots))
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            await bridge.cleanup()
    if len(results) != len(queue):
        publish("paused")
        return
    phase = "scoring"
    publish("scoring")
    for bench in BENCHES:
        await asyncio.to_thread(score, bench, items[bench], sources, results)
    publish("complete")


if __name__ == "__main__":
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            asyncio.run(run())
        except BaseException as exc:
            write(ROOT / "fatal.json", {"at": now(), "type": type(exc).__name__, "error": str(exc)})
            raise

"""On A6000, switch the paused Flash run to a separate paired 27B evaluation."""

import base64
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path("/mnt/lc_share/czj")
FLASH = ROOT / "runs/flash-ipibench-egoproactive-20261117T114237Z"
FLASH_SERVICES = ROOT / "services/flash-q8/a6000-3x2-4slot-20261114"
SOURCE = ROOT / "services/qwen3.8-27b"
PYTHON = ROOT / "streaming-video-repro/envs/joyai/bin/python"
STAGE = Path(__file__).resolve().parent
RECORD = STAGE / "deployment.json"
MODEL = "qwen3.8-27b"
REVISION = "foreground-async-window-review-speech-repair-20261118"
PORTS = (18136, 18137, 18138)
BENCHES = ("ipibench", "egoproactive")
CONTEXT = 262144
OPENER = build_opener(ProxyHandler({}))
RUN_ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def status(meta, phase, **fields):
    meta.update(phase=phase, updated_at=now(), **fields)
    write(RECORD, meta)
    print(now(), phase, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def http(port, route, data=None, *, timeout=8):
    request = Request(f"http://127.0.0.1:{port}{route}",
                      data=None if data is None else json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def available(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def wait_for(predicate, seconds, message):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := predicate():
            return value
        time.sleep(2)
    raise TimeoutError(message)


def process_info(pid):
    proc = Path("/proc") / str(pid)
    try:
        fields = (proc / "stat").read_text().split(") ", 1)[1].split()
        args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if fields[0] != "Z" and args[0]:
            return args, fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        pass
    return [], None


def flash_nodes():
    nodes = []
    for i in range(3):
        cards = [2*i, 2*i+1]
        path = FLASH_SERVICES / f"gpu-{cards[0]}-{cards[1]}"
        config = read(path / "config.json")
        launch = read(path / "launch.json")
        args, started = process_info(launch["pid"])
        if (config["gpu"] != cards or config["port"] != 18096+i
                or b"serve.server" not in args or os.fsencode(path / "config.json") not in args):
            raise RuntimeError(f"Could not verify ownership of the Flash service on GPUs {cards}")
        proc = Path("/proc") / str(launch["pid"])
        cwd = Path(os.readlink(proc / "cwd"))
        assert cwd == ROOT / "Strata"
        assert re.fullmatch(r"\d+(?:[-,]\d+)*", launch["cpu_affinity"])
        environment = dict(pair.split(b"=", 1) for pair in (proc / "environ").read_bytes().split(b"\0") if b"=" in pair)
        nodes.append({"path": path, "cards": cards, "port": config["port"], "launch": launch,
                      "started": started, "args": args, "cwd": cwd, "environment": environment})
    return nodes


def embedding_probe():
    response = http(18112, "/v1/embeddings", {"model": "qwen3-embedding-8b",
        "input": ["I am placing a cup on the table."], "encoding_format": "float"}, timeout=90)
    assert len(response["data"][0]["embedding"]) == 4096


def trace_metadata(path):
    revision = origin = None
    with (path / "events.jsonl").open() as stream:
        for number, line in enumerate(stream):
            if number >= 80:
                break
            event = json.loads(line)
            if event["event"] == "session_started":
                revision = event.get("prompt_revision")
            elif event["event"] == "session_restored":
                origin = event.get("original_trace")
                break
            elif event["event"] == "foreground_request":
                break
    return revision, origin


def compatible_result(path):
    trace = (path / "trace").resolve()
    visited = set()
    while trace:
        if trace in visited or not trace.is_relative_to(FLASH):
            return False
        visited.add(trace)
        try:
            revision, origin = trace_metadata(trace)
        except (OSError, ValueError):
            return False
        if revision != REVISION:
            return False
        trace = Path(origin).resolve() if origin else None
    return True


def substitute(source, previous, replacement):
    if source.count(previous) != 1:
        raise ValueError(f"Expected one evaluator section beginning {previous[:70]!r}")
    return source.replace(previous, replacement)


def paired_evaluator():
    previous = FLASH / "evaluate.py"
    marker = read(FLASH / "speech-repair-cutover/status.json")
    assert marker["revision"] == REVISION and marker["evaluator_sha"] == sha(previous)
    source = previous.read_text()
    source = substitute(source, "PORTS = (18096, 18097, 18098)", f"PORTS = {PORTS!r}")
    source = substitute(source, 'FLASH = "qwen3.8-flash-next-unsloth-q8_0"', f"FLASH = {MODEL!r}")
    start = source.index("    ipi_candidates = sorted")
    end = source.index("\n\n\ndef folder", start)
    source = source[:start] + '''    selection = load(ROOT / "paired-selection.json")["indices"]
    assert all(len(selection[b]) >= 6 and len(set(selection[b])) == len(selection[b])
               and all(0 <= i < len(items[b]) for i in selection[b]) for b in BENCHES)
    ipi_candidates = sorted(selection["ipibench"], key=lambda i:
                            items["ipibench"][i]["annotation"]["video_ed"]
                            - items["ipibench"][i]["annotation"]["video_st"])
    def ego_frames(i):
        _, manifest = cache_path(sources, "egoproactive", items["egoproactive"][i], sample_fps=1.0)
        return len(load(manifest))
    ego_candidates = sorted(selection["egoproactive"], key=ego_frames)
    pilot = combine([("ipibench", i) for i in ipi_candidates[:6]],
                    [("egoproactive", i) for i in ego_candidates[:6]])
    queue = combine([("ipibench", i) for i in selection["ipibench"]],
                    [("egoproactive", i) for i in selection["egoproactive"]])
    return items, sources, pilot, queue''' + source[end:]
    source = substitute(source, '    predictions = []\n    for index, item in enumerate(items):',
        '''    indices = sorted(index for name, index in results if name == bench)
    items = [items[index] for index in indices]
    predictions = []
    for index, item in zip(indices, items, strict=True):''')
    source = substitute(source, '"total": len(items[bench]), "completed": counts[bench]["completed"],',
        '"total": sum(name == bench for name, _ in queue), "completed": counts[bench]["completed"],')
    start = source.index("        ready = await asyncio.gather")
    end = source.index("        bridge, embedding_base", start)
    source = source[:start] + '''        ready = await asyncio.gather(*(client.get(f"http://127.0.0.1:{port}/v1/models") for port in PORTS))
        for response in ready:
            response.raise_for_status()
            if not any(item.get("id") == FLASH and item.get("max_model_len") >= 131072
                       for item in response.json().get("data", [])):
                raise RuntimeError(f"Unexpected 27B service at {response.url}")
''' + source[end:]
    source = source.replace('"""Evaluate IPIBench and EgoProactive through one 12-slot Flash pool."""',
                            '"""Evaluate the selected IPIBench and EgoProactive pairs through 27B."""')
    compile(source, str(STAGE / "evaluate.py"), "exec")
    return source


def prepare_run():
    evaluator = paired_evaluator()
    selection_file = STAGE / "paired-selection.json"
    if selection_file.is_file():
        frozen = read(selection_file)
        assert frozen["revision"] == REVISION and Path(frozen["flash_run"]) == FLASH
        assert (STAGE / "evaluate.py").read_text() == evaluator
        return {bench: len(frozen["indices"][bench]) for bench in BENCHES}
    selections, comparisons = {}, {}
    for bench in BENCHES:
        candidates = []
        for result_file in sorted((FLASH / bench / "cases").glob("*/result.json")):
            row = read(result_file)
            directory = Path(row["directory"]).resolve()
            if row["status"] in {"completed", "failed"} and compatible_result(directory):
                candidates.append({"index": row["index"], "flash_status": row["status"],
                                   "flash_directory": str(directory)})
        if len(candidates) < 6:
            raise RuntimeError(f"Only {len(candidates)} comparable {bench} samples")
        selections[bench] = [row["index"] for row in candidates]
        comparisons[bench] = candidates
    (STAGE / "evaluate.py").write_text(evaluator)
    shutil.copytree(FLASH / "harness_snapshot/streaming_agent", STAGE / "harness_snapshot/streaming_agent",
                    ignore=shutil.ignore_patterns("__pycache__", "node_modules", "*.pyc"))
    snapshot = STAGE / "harness_snapshot/streaming_agent/agent_protocol.py"
    assert REVISION in snapshot.read_text()
    for bench, manifest in (("ipibench", "selected.json"), ("egoproactive", "selected.jsonl")):
        destination = STAGE / bench
        destination.mkdir()
        for name in ("base-config.json", manifest):
            shutil.copy2(FLASH / bench / name, destination / name)
    shutil.copytree(FLASH / "ipibench/official", STAGE / "ipibench/official",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    shutil.copy2(FLASH / "ipibench/scoring-policy.json", STAGE / "ipibench/scoring-policy.json")
    shutil.copy2(FLASH / "egoproactive/official_evaluator.py", STAGE / "egoproactive/official_evaluator.py")
    sources = read(FLASH / "egoproactive/sources.json")
    sources["official_evaluator"] = str(STAGE / "egoproactive/official_evaluator.py")
    write(STAGE / "egoproactive/sources.json", sources)
    write(selection_file, {"at": now(), "revision": REVISION, "flash_run": str(FLASH),
                           "indices": selections, "comparisons": comparisons})
    return {bench: len(selected) for bench, selected in selections.items()}


def gpu_headroom(nodes):
    values = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total,memory.free",
                                      "--format=csv,noheader,nounits"], text=True, timeout=10)
    free = {}
    for line in values.splitlines():
        card, total, spare = map(int, line.split(","))
        free[card] = spare
        if spare < total*.85 + 512:
            return None
    return free if set(free) == {card for node in nodes for card in node["cards"]} else None


def launch_server(meta, node, port, *, context=CONTEXT, log_name="server.log"):
    index = PORTS.index(port)
    directory = STAGE / "services" / f"gpu-{2*index}-{2*index+1}"
    directory.mkdir(parents=True, exist_ok=True)
    original = SOURCE / "start.sh"
    assert sha(original) == meta["command_sha"]
    script = substitute(original.read_text(), "export PATH=/root/miniforge3/envs/qwen38-vllm/bin:$PATH",
                        f'export PATH="{meta["vllm_bin"]}:$PATH"')
    if context != CONTEXT:
        script = substitute(script, "--max-model-len 262144", f"--max-model-len {context}")
        script = substitute(script, "context 262144", f"context {context}")
    launcher = directory / "start.sh"
    launcher.write_text(script)
    env = dict(os.environ, QWEN_INSTANCE_INDEX=str(index), QWEN_PORT=str(port),
               QWEN_MODEL_DIR=meta["model"], QWEN_CUDA_DEVICES=",".join(map(str, node["cards"])))
    if meta.get("sampler") == "pytorch":
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    with (directory / log_name).open("ab", buffering=0) as log:
        process = subprocess.Popen(["taskset", "-c", node["launch"]["cpu_affinity"], "bash", str(launcher)],
                                   env=env, cwd=directory, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    return {"pid": process.pid, "process": process, "directory": directory, "port": port,
            "cards": node["cards"], "context": context}


def loaded(servers):
    for server in servers:
        if server["process"].poll() is not None:
            raise RuntimeError(f"27B exited during startup on GPUs {server['cards']}. See {server['directory']}")
        try:
            models = http(server["port"], "/v1/models")["data"]
        except (OSError, ValueError, KeyError):
            return False
        if not any(m.get("id") == MODEL and m.get("max_model_len") == server["context"] for m in models):
            return False
    return True


def vision_probe(server):
    image = base64.b64encode((SOURCE / "vision-check.png").read_bytes()).decode("ascii")
    response = http(server["port"], "/v1/chat/completions", {
        "model": MODEL, "temperature": 0, "max_tokens": 80,
        "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": 'Inspect this picture and return a short JSON object with a ready key.'},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        ]}],
    }, timeout=150)
    content = response["choices"][0]["message"]["content"]
    if not isinstance(json.loads(content), dict):
        raise ValueError(f"Invalid 27B vision response on {server['port']}")


def stop_owned(processes):
    for server in processes:
        if server["process"].poll() is None:
            try:
                os.killpg(server["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
    for server in processes:
        if server["process"].poll() is None:
            server["process"].wait(timeout=60)


def restore_flash(nodes):
    old_deployment = read(FLASH_SERVICES / "deployment.json")
    for node in nodes:
        if process_info(node["launch"]["pid"])[0]:
            continue
        if not available(node["port"]):
            raise RuntimeError(f"Flash port {node['port']} was reused")
        args = [b"/usr/bin/taskset", b"-c", os.fsencode(node["launch"]["cpu_affinity"]), *node["args"]]
        with (node["path"] / "server.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(args, env=node["environment"], cwd=node["cwd"],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        write(node["path"] / "launch.json", {**node["launch"], "pid": process.pid, "created_at": now()})
        for row in old_deployment["instances"]:
            if row["port"] == node["port"]:
                row["pid"] = process.pid
    write(FLASH_SERVICES / "deployment.json", old_deployment)


def flash_healthy(nodes):
    try:
        return all(http(node["port"], "/health").get("loaded") for node in nodes)
    except (OSError, ValueError):
        return False


def flash_idle(nodes):
    try:
        return all(http(node["port"], "/v1/status").get("activity", {}).get("in_flight") == 0
                   for node in nodes)
    except (OSError, ValueError):
        return False


def spawn_evaluation(directory):
    with (directory / "runner.log").open("ab", buffering=0) as log:
        process = subprocess.Popen([str(PYTHON), "-B", "-u", str(directory / "evaluate.py")],
                                   env=RUN_ENV, cwd=directory, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (directory / "runner.pid").write_text(f"{process.pid}\n")
    return process


def evaluation_running(process):
    if process.poll() is not None:
        raise RuntimeError(f"Paired evaluation exited with status {process.returncode}")
    try:
        state = read(STAGE / "status.json")
    except (OSError, ValueError):
        return False
    return state if state["pid"] == process.pid and state["active"] else False


def stop_restarted_evaluation(meta, stop):
    pause = read(STAGE / "retry-flash-pause.json")
    pid = pause["pid"]
    assert pid == meta["old_pid"] and pause["marker"] == meta["stop_marker"]
    original = read(STAGE / "paired-selection.json")
    restarted = {tuple(entry) for entry in pause["queue"]}
    assert not any(i in original["indices"][bench] for bench, i in restarted)
    assert int((FLASH / "runner.pid").read_text()) == pid
    argv, started = process_info(pid)
    if not argv:
        return
    assert os.fsencode(FLASH / "evaluate.py") in argv
    deadline = time.monotonic() + 75
    while time.monotonic() < deadline:
        state = read(FLASH / "status.json")
        if state["status"] in {"paused", "complete"} or not process_info(pid)[0]:
            return
        if state["active"] and all(row["benchmark"] == "egoproactive" for row in state["active"]):
            break
        time.sleep(2)
    state = read(FLASH / "status.json")
    active = {(row["benchmark"], row["index"]) for row in state["active"]}
    if state["status"] in {"paused", "complete"} or not process_info(pid)[0]:
        return
    assert state["pid"] == pid and active and active <= restarted
    assert stop.read_text() == meta["stop_marker"] and process_info(pid)[1] == started
    proc_status = (Path("/proc") / str(pid) / "status").read_text()
    masks = re.findall(r"^Sig(?:Ign|Cgt):\s+([0-9a-f]+)$", proc_status, re.MULTILINE)
    assert len(masks) == 2 and all(not int(mask, 16) & (1 << (signal.SIGUSR1 - 1)) for mask in masks)
    write(STAGE / "retry-flash-interrupted.json", {"at": now(), "pid": pid, "cases": sorted(active),
                                                  "benchmarks": state["benchmarks"]})
    os.kill(pid, signal.SIGUSR1)
    wait_for(lambda: not process_info(pid)[0], 20, "Restarted Flash runner did not exit")


def main():
    meta = read(RECORD)
    assert meta["phase"] == "draining_flash"
    assert Path(meta["run"]) == STAGE and Path(meta["flash_run"]) == FLASH
    stop = FLASH / "STOP"
    assert stop.read_text() == meta["stop_marker"]
    servers = []
    previous = []
    evaluation = None
    try:
        if meta.get("sampler") == "pytorch":
            stop_restarted_evaluation(meta, stop)
        with (FLASH / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            saved = read(FLASH / "status.json")
            interrupted = STAGE / "retry-flash-interrupted.json"
            if saved["status"] not in {"paused", "complete"} or saved["active"]:
                assert interrupted.is_file() and read(interrupted)["pid"] == saved["pid"]
                assert not process_info(saved["pid"])[0]
            assert saved["pid"] == meta["old_pid"] and stop.read_text() == meta["stop_marker"]
            status(meta, "flash_saved", flash_counts=saved["benchmarks"])
            sample_counts = prepare_run()
            previous = flash_nodes()
            status(meta, "stopping_flash_services", paired_samples=sample_counts)
            wait_for(lambda: flash_idle(previous), 240, "The Flash services still have active requests")
            for node in previous:
                assert process_info(node["launch"]["pid"])[1] == node["started"]
            for node in previous:
                os.kill(node["launch"]["pid"], signal.SIGTERM)
            wait_for(lambda: all(not process_info(n["launch"]["pid"])[0] and available(n["port"]) for n in previous),
                     100, "Flash services have not released their ports")
            free = wait_for(lambda: gpu_headroom(previous), 100, "There is insufficient GPU memory for 27B")
            embedding_probe()
            for node, port in zip(previous, PORTS, strict=True):
                log_name = "server-pytorch.log" if meta.get("sampler") == "pytorch" else "server.log"
                servers.append(launch_server(meta, node, port, log_name=log_name))
            status(meta, "starting_27b", gpu_free_before_launch=free, instance_pids=[s["pid"] for s in servers])
            wait_for(lambda: loaded(servers), 900, "27B instances did not become ready")
            for server in servers:
                vision_probe(server)
            embedding_probe()
            status(meta, "services_ready", model_id=MODEL, model_context=CONTEXT,
                   vision_verified=[s["port"] for s in servers], embedding_dims=4096)
        evaluation = spawn_evaluation(STAGE)
        state = wait_for(lambda: evaluation_running(evaluation), 150, "Paired evaluation did not start")
        status(meta, "benchmark_running", runner_pid=evaluation.pid,
               benchmark_phase=state["phase"], active=len(state["active"]))
    except BaseException as error:
        failed_phase = meta["phase"]
        status(meta, "deployment_error", failed_at=failed_phase, error=f"{type(error).__name__}: {error}")
        if evaluation is not None and evaluation.poll() is None:
            raise
        try:
            stop_owned(servers)
            if previous:
                restore_flash(previous)
                wait_for(lambda: flash_healthy(previous), 450, "Flash rollback did not become healthy")
            if meta.get("sampler") == "pytorch":
                status(meta, "flash_restored_paused", failed_at=failed_phase,
                       error=f"{type(error).__name__}: {error}")
            else:
                if stop.read_text() == meta["stop_marker"]:
                    stop.unlink()
                    if read(FLASH / "status.json")["status"] == "paused":
                        spawn_evaluation(FLASH)
                status(meta, "rolled_back", failed_at=failed_phase, error=f"{type(error).__name__}: {error}")
        except Exception as rollback_error:
            status(meta, "rollback_error", failed_at=failed_phase,
                   rollback_error=f"{type(rollback_error).__name__}: {rollback_error}")
        raise


if __name__ == "__main__":
    main()

"""Temporarily use GPU 4 for the single-frame Qwen3.5-9B benchmark."""

import asyncio
import json
from pathlib import Path
import os
import re
import signal
import socket
import subprocess
import time
from urllib.request import ProxyHandler, build_opener

from split_window_latency import MODEL, log, run_trials


ROOT = Path("/mnt/lc_share/czj")
MODEL_PATH = ROOT / "models/Qwen3.5-9B"
PAIRED_RUN = ROOT / "runs/qwen38-27b-paired-a6000-20261119T042737Z"
OLD_PORT = 18138
TEST_PORT = 18146
TEST_MODEL = "qwen3.5-9b"
OPENER = build_opener(ProxyHandler({}))


def get(port, path):
    with OPENER.open(f"http://127.0.0.1:{port}{path}", timeout=3) as response:
        return response.read()


def model_ready(port, model):
    try:
        entries = json.loads(get(port, "/v1/models"))["data"]
        return model in {entry["id"] for entry in entries}
    except (OSError, ValueError, KeyError):
        return False


def idle(port):
    text = get(port, "/metrics").decode()
    for name in ("running", "waiting"):
        values = re.findall(rf"^vllm:num_requests_{name}\{{[^\n]*\}} (\S+)$", text, re.M)
        if not values or any(float(value) != 0 for value in values):
            return False
    return True


def free_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def wait_for(label, check, timeout, process=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"{label}: process exited with code {process.returncode}")
        if check():
            return
        time.sleep(2)
    raise TimeoutError(label)


def arguments(proc):
    try:
        return (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")
    except (OSError, UnicodeDecodeError):
        return []


def saved_replica():
    active = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        args = arguments(proc)
        if len(args) < 7 or args[2:4] != ["serve", str(ROOT / "models/Qwen3.8-27B")]:
            continue
        if "--port" not in args or args[args.index("--port") + 1] != str(OLD_PORT):
            continue
        cwd = (proc / "cwd").resolve()
        assert cwd == PAIRED_RUN / "services/gpu-4-5"
        assert proc.stat().st_uid == os.geteuid()
        assert args[1].endswith("/bin/vllm")
        env = dict(item.decode().split("=", 1) for item in
                   (proc / "environ").read_bytes().split(b"\0") if b"=" in item)
        assert env["CUDA_VISIBLE_DEVICES"] == "4,5"
        active.append((proc, args, cwd, env))
    if len(active) != 1:
        raise RuntimeError(f"Expected one owned 27B replica on port {OLD_PORT}; found {len(active)}")
    return active[0]


def gpu_has_room():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    cards = {card: (total, free) for card, total, free in
             [tuple(map(int, line.split(","))) for line in output.splitlines()]}
    return all(cards[card][1] >= cards[card][0] * 0.85 + 256 for card in (4, 5))


def start_server(args, env, cwd, log_path):
    with log_path.open("ab", buffering=0) as stream:
        return subprocess.Popen(args, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def stop_test_server(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


def interrupt(signum, _):
    raise SystemExit(128 + signum)


def main():
    assert (MODEL_PATH / "model.safetensors.index.json").is_file()
    proc, original, cwd, original_env = saved_replica()
    assert json.loads((PAIRED_RUN / "status.json").read_text())["status"] == "complete"
    assert free_port(TEST_PORT) and model_ready(OLD_PORT, MODEL)
    for _ in range(3):
        if not idle(OLD_PORT):
            raise RuntimeError("The 27B replica on GPU 4/5 is serving requests")
        time.sleep(1)
    if arguments(proc) != original:
        raise RuntimeError("The idle replica changed before the switch")

    run_dir = Path.cwd()
    test_args = original.copy()
    test_args[3] = str(MODEL_PATH)
    for flag, value in {
        "--served-model-name": TEST_MODEL, "--tensor-parallel-size": "1",
        "--max-model-len": "131072", "--port": str(TEST_PORT),
    }.items():
        test_args[test_args.index(flag) + 1] = value
    test_env = {**original_env, "CUDA_VISIBLE_DEVICES": "4", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1"}
    test_server = None
    stopped_original = False
    for signum in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupt)
    try:
        log("switching_replica", port=OLD_PORT, original_gpus=[4, 5], test_gpus=[4])
        os.kill(int(proc.name), signal.SIGTERM)
        stopped_original = True
        wait_for("27B replica did not release GPU 4/5",
                 lambda: free_port(OLD_PORT) and gpu_has_room(), timeout=90)
        test_server = start_server(test_args, test_env, run_dir, run_dir / "qwen35-9b.log")
        log("loading_9b", pid=test_server.pid, gpu=4, port=TEST_PORT)
        wait_for("9B API startup; see qwen35-9b.log",
                 lambda: model_ready(TEST_PORT, TEST_MODEL), timeout=540, process=test_server)
        log("ready_9b", gpu=4, port=TEST_PORT)
        return asyncio.run(run_trials(1, model=TEST_MODEL, port_override=TEST_PORT))
    finally:
        if test_server is not None:
            stop_test_server(test_server)
        if stopped_original and not model_ready(OLD_PORT, MODEL):
            wait_for("GPU 4/5 did not become available to restore 27B",
                     lambda: free_port(OLD_PORT) and gpu_has_room(), timeout=90)
            restored = start_server(original, original_env, cwd, run_dir / "restored-27b.log")
            log("restoring_27b", pid=restored.pid, port=OLD_PORT)
            wait_for("27B restore; see restored-27b.log",
                     lambda: model_ready(OLD_PORT, MODEL), timeout=540, process=restored)
            log("restored_27b", pid=restored.pid, port=OLD_PORT, gpus=[4, 5])


if __name__ == "__main__":
    raise SystemExit(main())

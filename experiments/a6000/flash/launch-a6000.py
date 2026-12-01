"""Create and start a fresh, reproducible benchmark run on A6000."""

from pathlib import Path
import json
import shlex
import subprocess


local = Path(__file__).resolve().parent
script = r"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


base = Path("/mnt/lc_share/czj")
parent = (base / "runs").resolve(strict=True)
repo = base / "EgoStreamingAgent"
old_ipi = parent / "ipibench-qwen38-27b-windowhit-1fps-20261103T113112Z"
old_ego = parent / "egoproactive-qwen38-27b-offline-1fps-20261103T102532Z"
expected_revision = "foreground-iterative-activity-memory-20261117"
assert expected_revision in (repo / "streaming_agent/agent_protocol.py").read_text()
assert expected_revision in (repo / "streaming_agent/runtime.py").read_text()
sources = load(old_ego / "configs/sources.json")
annotation = Path(sources["annotation_root"]) / "egoproactive/wearable_ai_2026_egoproactive_val_700.jsonl"
official_ego = Path(sources["official_evaluator"])
original_ego = load(old_ego / "experiment.json")
assert digest(annotation) == original_ego["annotation_sha256"]
assert digest(official_ego) == original_ego["official_evaluator_sha256"]
original_ipi = load(old_ipi / "experiment.json")
for relative, expected in original_ipi["source_hashes"].items():
    path = (old_ipi / "official" / relative).resolve()
    assert path.is_relative_to((old_ipi / "official").resolve())
    assert digest(path) == expected, relative
assert len(load(old_ipi / "inputs/selected.json")) == 3738
assert len([line for line in annotation.read_text().splitlines() if line.strip()]) == 700
code = sys.stdin.buffer.read()
compile(code, "evaluate.py", "exec")
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
run = parent / f"flash-ipibench-egoproactive-{stamp}"
run.mkdir()
ipi, ego = run / "ipibench", run / "egoproactive"
ipi.mkdir()
ego.mkdir()
(run / "evaluate.py").write_bytes(code)
shutil.copytree(repo / "streaming_agent", run / "harness_snapshot/streaming_agent",
                ignore=shutil.ignore_patterns("node_modules", "__pycache__", "*.pyc"))
shutil.copytree(old_ipi / "official", ipi / "official",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copy2(old_ipi / "inputs/selected.json", ipi / "selected.json")
shutil.copy2(old_ipi / "scoring-policy.json", ipi / "scoring-policy.json")
shutil.copy2(annotation, ego / "selected.jsonl")
shutil.copy2(official_ego, ego / "official_evaluator.py")
sources["official_evaluator"] = str(ego / "official_evaluator.py")
write(ego / "sources.json", sources)
for destination, previous in ((ipi, old_ipi), (ego, old_ego)):
    original = load(previous / "configs/instance-0.json")
    assert original["runtime"]["memory_on_rotation"] is True
    for key in ("base_url", "model", "api_key", "api_key_file", "api_key_env"):
        original["foreground"].pop(key, None)
    write(destination / "base-config.json", original)
write(run / "experiment.json", {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "host": os.uname().nodename, "harness_source": str(repo),
    "harness_prompt_revision": expected_revision,
    "harness_runtime_sha256": digest(run / "harness_snapshot/streaming_agent/runtime.py"),
    "foreground_model": "qwen3.8-flash-next-unsloth-q8_0",
    "foreground_urls": [f"http://127.0.0.1:{port}/v1" for port in (18096, 18097, 18098)],
    "slots_per_service": 4, "total_slots": 12,
    "embedding_model": "qwen3-embedding-8b",
    "embedding_url": "http://127.0.0.1:18112/v1/embeddings",
    "embedding_transport": "convert text messages to OpenAI input; preserve the query instruction",
    "sample_fps": 1, "context_frame_budget": 128, "totals": {"ipibench": 3738, "egoproactive": 700},
    "inference_batch": {"ipibench": 1, "egoproactive": 8},
    "ipibench_sample_sha256": digest(ipi / "selected.json"),
    "egoproactive_sample_sha256": digest(ego / "selected.jsonl"),
    "egoproactive_official_evaluator_sha256": digest(ego / "official_evaluator.py"),
    "ipibench_official_source_sha256": original_ipi["source_hashes"],
})
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
           PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
with (run / "runner.log").open("ab", buffering=0) as log:
    process = subprocess.Popen([sys.executable, "-B", "-u", str(run / "evaluate.py")],
                               cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
(run / "runner.pid").write_text(str(process.pid) + "\n", encoding="ascii")
print(json.dumps({"run": str(run), "pid": process.pid}), flush=True)
"""
python = "/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python"
with (local / "evaluate.py").open("rb") as code:
    process = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
         "ConnectTimeout=10", "A6000", python + " -B -c " + shlex.quote(script)],
        stdin=code, stdout=subprocess.PIPE, check=True, timeout=55)
result = json.loads(process.stdout)
(local / "active-run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result))

"""Drain the running benchmark and restart from its durable results with stable EOF."""

from pathlib import Path
import json
import shlex
import subprocess


work = Path(__file__).resolve().parent
active = json.loads((work / "active-run.json").read_text())
controller = r"""
import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path, data, mode=0o644):
    fd, temporary = tempfile.mkstemp(prefix=".eof-cutover-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            os.fchmod(output.fileno(), mode)
            output.write(data)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save(path, value):
    atomic(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


root = Path(sys.argv[1])
old_pid = int(sys.argv[2])
stop = root / "STOP"
marker = b"user-requested stable EOF cutover\n"
source = Path("/mnt/lc_share/czj/EgoStreamingAgent/streaming_agent/foreground.py")
target = root / "harness_snapshot/streaming_agent/foreground.py"
record_path = root / "eof-prefix-cutover.json"
old_hash = "ff8a84b422ad09594fe235a1807718f6721f720a645728ffcc1bddaed4d89bea"
new_hash = "2cf706481b9bedfeaf96d2b352568b20966ab60f7cfdb4820a85e1593cbe54db"
record = {"state": "draining", "requested_at": now(), "original_pid": old_pid,
          "old_foreground_sha256": old_hash, "new_foreground_sha256": new_hash}
try:
    old_code, new_code = target.read_bytes(), source.read_bytes()
    assert digest(old_code) == old_hash and digest(new_code) == new_hash
    assert read(root / "status.json")["pid"] == old_pid
    assert str(root / "evaluate.py").encode() in (Path(f"/proc/{old_pid}/cmdline")).read_bytes().split(b"\0")
    with stop.open("xb") as f:
        f.write(marker)
    save(record_path, record)
    with (root / "run.lock").open("a") as lease:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX)
        assert stop.read_bytes() == marker, "The evaluation stop marker changed"
        previous = read(root / "status.json")
        if previous["status"] == "complete":
            stop.unlink()
            save(record_path, {**record, "state": "already_completed", "finished_at": now()})
            raise SystemExit(0)
        assert previous["status"] == "paused" and not previous["active"], "Original runner did not pause cleanly"
        record["paused_at"] = now()
        record["previous_benchmark_counts"] = previous["benchmarks"]
        record["previous_embedding_counts"] = previous["embedding"]
        record["cases_finished_with_old_eof"] = {
            bench: [str(path.relative_to(root)) for path in sorted((root / bench / "cases").glob("*/result.json"))]
            for bench in ("ipibench", "egoproactive")
        }
        atomic(root / "foreground-before-eof-cutover.py.txt", old_code)
        assert target.read_bytes() == old_code
        atomic(target, new_code, stat.S_IMODE(target.stat().st_mode))
        assert digest(target.read_bytes()) == new_hash
        record["installed_at"] = now()
        record["state"] = "installed"
        save(record_path, record)
        stop.unlink()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    with (root / "runner.log").open("ab", buffering=0) as log:
        log.write((json.dumps({"at": now(), "event": "eof_prefix_cutover",
                              "previous_counts": previous["benchmarks"], "new_foreground_sha256": new_hash}) + "\n").encode())
        process = subprocess.Popen([sys.executable, "-B", "-u", str(root / "evaluate.py")],
                                   cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    atomic(root / "runner.pid", (str(process.pid) + "\n").encode())
    save(record_path, {**record, "state": "restarted", "new_runner_pid": process.pid, "restarted_at": now()})
except Exception as error:
    save(record_path, {**record, "state": "error", "error": f"{type(error).__name__}: {error}", "at": now()})
    raise
"""
launcher = r"""
from pathlib import Path
import json
import subprocess
import sys

record = json.loads(sys.stdin.read())
root, pid = Path(record["run"]), int(record["pid"])
assert root.parent == Path("/mnt/lc_share/czj/runs") and root.name.startswith("flash-ipibench-egoproactive-")
assert root.resolve() == root
assert not (root / "STOP").exists()
entry = root / "cutover-stable-eof.py"
with entry.open("x") as handle:
    handle.write(record["controller"])
with (root / "eof-prefix-cutover.log").open("ab", buffering=0) as log:
    child = subprocess.Popen([sys.executable, "-B", "-u", str(entry), str(root), str(pid)],
                             cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps({"run": str(root), "cutover_pid": child.pid}))
"""
python = "/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python"
subprocess.run(
    ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
     "-o", "ConnectTimeout=8", "A6000", python + " -B -c " + shlex.quote(launcher)],
    input=json.dumps({**active, "controller": controller}).encode(), check=True, timeout=20,
)

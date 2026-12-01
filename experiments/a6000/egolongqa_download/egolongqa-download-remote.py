"""Download the official EgoLongQA validation data on A6000."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path("/mnt/lc_share/czj/benchmarks/EgoLongQA")
MIRROR = "https://hf-mirror.com"
REPO = "facebook/wearable-ai"
LABELS = "egolongqa/wearable_ai_2026_egolongqa_val_700.jsonl"
VIDEO_DIR = "egolongqa/val"
WORKERS = 10


def safe_error(error):
    result = {"type": type(error).__name__}
    while error is not None:
        response = getattr(error, "response", None)
        if isinstance(error, HTTPError):
            status, headers = error.code, error.headers
        elif response is not None:
            status, headers = response.status_code, response.headers
        else:
            error = error.__cause__
            continue
        result["http"] = status
        name = headers.get("X-Error-Code", "")
        if re.fullmatch(r"[A-Za-z0-9._-]{1,60}", name):
            result["code"] = name
        break
    return result


def official_annotations(token):
    request = Request(f"{MIRROR}/datasets/{REPO}/resolve/main/{LABELS}",
                      headers={"User-Agent": "huggingface_hub/EgoLongQA"})
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with build_opener(ProxyHandler({})).open(request, timeout=20) as response:
        raw = response.read(2_000_000)
        revision = response.headers.get("X-Repo-Commit", "")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    names = [row["video_path"] for row in records]
    if (len(names) != 700 or len(set(names)) != 700
            or not all(re.fullmatch(r"[A-Za-z0-9_.-]+\.mp4", name) for name in names)
            or not all(row["mcq_answer"] in {"A", "B", "C", "D"} for row in records)):
        raise ValueError("Unexpected annotation schema")
    return raw, names, revision if re.fullmatch(r"[a-f0-9]{40}", revision) else "main"


def atomic_write(path, data):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def report(state, phase, **values):
    state.update(phase=phase, updated_at=datetime.now(timezone.utc).isoformat(), **values)
    atomic_write(ROOT / "download-status.json", (json.dumps(state, indent=2) + "\n").encode())


def video_size(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing MP4")
    with path.open("rb") as stream:
        if b"ftyp" not in stream.read(64):
            raise ValueError("Invalid MP4 header")
    return path.stat().st_size


def downloader(token, revision):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(name, None)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)

    from huggingface_hub import configure_http_backend, hf_hub_download
    import requests

    def direct_session():
        session = requests.Session()
        session.trust_env = False
        return session

    configure_http_backend(backend_factory=direct_session)

    def fetch(relative):
        return Path(hf_hub_download(repo_id=REPO, filename=relative, repo_type="dataset",
                                    revision=revision, endpoint=MIRROR, token=token,
                                    etag_timeout=20, local_dir=ROOT))

    return fetch


def run(token, revision, names, state):
    fetch = downloader(token, revision)
    started = time.monotonic()
    finished = {}
    failures = {}
    report(state, "checking_first_video", pid=os.getpid())

    def one(name):
        for attempt in range(2):
            try:
                return name, video_size(fetch(f"{VIDEO_DIR}/{name}")), None
            except Exception as error:
                result = safe_error(error)
                if attempt == 0 and result.get("http") not in (401, 403, 404):
                    time.sleep(2)
                    continue
                return name, 0, result

    def collect(item):
        name, size, error = item
        if error:
            failures[name] = error
        else:
            finished[name] = size
        report(state, "downloading", completed=len(finished), failed=len(failures),
               bytes=sum(finished.values()), elapsed_seconds=round(time.monotonic()-started, 1),
               recent_error=error or state.get("recent_error"))

    collect(one(names[0]))
    if not finished:
        report(state, "blocked", failures=failures)
        return
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        pending = [pool.submit(one, name) for name in names[1:]]
        for future in as_completed(pending):
            collect(future.result())

    metadata = []
    for relative in ("README.md", "LICENSE", "starter_kit/run_evaluation.py"):
        try:
            fetch(relative)
            metadata.append(relative)
        except Exception:
            continue
    report(state, "verifying", metadata=metadata)
    actual = {name: video_size(ROOT / VIDEO_DIR / name) for name in finished}
    if actual != finished:
        raise ValueError("Saved files changed unexpectedly")
    report(state, "complete" if len(actual) == len(names) else "incomplete", failures=failures)


def dispatch(token):
    raw, names, revision = official_annotations(token)
    if shutil.disk_usage(ROOT.parent).free < 250_000_000_000:
        print(json.dumps({"phase": "insufficient_disk", "total": len(names)}), flush=True)
        return
    target = ROOT / LABELS
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / ".download.lock").open("a+b")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"phase": "already_running", "status_file": str(ROOT / "download-status.json")}), flush=True)
        return
    if target.exists() and (target.is_symlink() or target.read_bytes() != raw):
        print(json.dumps({"phase": "annotation_conflict", "target": str(target)}), flush=True)
        return
    if not target.exists():
        atomic_write(target, raw)
    state = {"root": str(ROOT), "source": MIRROR, "repo": REPO, "revision": revision,
             "annotation_sha256": sha256(raw).hexdigest(), "total": len(names),
             "completed": 0, "failed": 0, "bytes": 0, "workers": WORKERS}
    report(state, "annotations_saved")
    pid = os.fork()
    if pid:
        print(json.dumps({"phase": "started", "pid": pid, "annotations": len(names),
                          "revision": revision, "root": str(ROOT)}), flush=True)
        lock.close()
        return
    try:
        os.setsid()
        with open(os.devnull, "rb") as null, (ROOT / "download-worker.log").open("ab", buffering=0) as output:
            os.dup2(null.fileno(), 0)
            os.dup2(output.fileno(), 1)
            os.dup2(output.fileno(), 2)
            run(token, revision, names, state)
    except BaseException as error:
        report(state, "failed", error=safe_error(error))
        os._exit(1)
    os._exit(0)

"""Read the finished 700-case run and export only a frozen failure-audit sample."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from random import Random
import re
import subprocess
from tarfile import open as open_tar

from failure_audit import AUDIT, OLD, dump
from originals import SSH


HERE = Path(__file__).resolve().parent
DEST = AUDIT / "full"

BASE = r"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import gzip
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re
import sys

root = Path("/mnt/lc_share/czj")
run = root / "runs/egolongqa-qwen38-27b-all700-20261120"
first = root / "runs/egolongqa-qwen38-27b-first100-20261119"
annotations = root / "benchmarks/EgoLongQA/egolongqa/wearable_ai_2026_egolongqa_val_700.jsonl"
truth = [json.loads(line) for line in annotations.read_text().splitlines() if line.strip()]
reads = {"memory_retrieve", "memory_browse", "memory_inspect"}
letters = set("ABCD")

def source(i):
    case = run / "cases" / f"{i:05d}"
    entry = json.loads((case / "result.json").read_text())
    directory = Path(entry["directory"]).resolve()
    assert entry["index"] == i
    assert entry["prediction"]["video_path"] == truth[i]["video_path"]
    assert directory.is_relative_to(case) or directory.is_relative_to(first / "cases" / f"{i:05d}")
    return entry, directory

def tail(trace):
    if not trace.is_file() or not trace.stat().st_size:
        return
    with trace.open("rb") as stream, mmap(stream.fileno(), 0, access=ACCESS_READ) as view:
        pos = view.rfind(b'"event": "user_input"')
        if pos < 0:
            return
        view.seek(view.rfind(b"\n", 0, pos) + 1)
        while line := view.readline():
            yield line

def scan(i):
    r, source_dir = source(i)
    gold = truth[i]["mcq_answer"]
    pred = r["prediction"]["mcq_answer"]
    outcome = "failed" if r["status"] != "completed" else (
        "correct" if pred == gold else "wrong" if pred in letters else "blank")
    value = {"id": i, "outcome": outcome, "pred": pred, "gold": gold,
             "writes": r.get("memory", {}).get("writes", 0), "rotations": r.get("memory", {}).get("rotations", 0),
             "retrievals": r.get("memory", {}).get("retrievals", 0), "category": truth[i]["category"],
             "q": truth[i]["question"], "error": r.get("error_code")}
    queued, results, ready, delivered, q, last = {}, {}, [], [], None, []
    markers = (b'"event": "user_input"', b'"event": "job_queued"', b'"event": "worker_result"',
               b'"event": "worker_error"', b'"event": "worker_failed"', b'"event": "answer_ready"',
               b'"event": "answer_delivered"', b'"event": "foreground_turn_skipped"',
               b'"event": "end_of_stream_completed"', b'"event": "session_closed"')
    for line in tail(source_dir / "trace/events.jsonl"):
        if not any(m in line[:180] for m in markers):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind = e["event"]
        if kind == "user_input":
            q = e["input_id"]
        elif kind == "job_queued" and e.get("kind") in reads:
            queued[e["id"]] = e["kind"]
        elif kind in {"worker_result", "worker_error", "worker_failed"} and e.get("job_id") in queued:
            results[e["job_id"]] = [kind, e.get("result", {}).get("total_matches")]
        elif kind == "answer_ready":
            ready.append({k: e[k] for k in ("receipt_id", "text", "source_input_ids", "task_ids", "turn_id") if k in e})
        elif kind == "answer_delivered":
            delivered.append(e.get("receipt_id"))
        elif kind in {"foreground_turn_skipped", "end_of_stream_completed", "session_closed"}:
            last.append(kind)
    value.update(question=q, queued=list(queued.values()), results=list(results.values()),
                 ready=ready, delivered=delivered, tail_events=last)
    return value
"""

CENSUS = r"""
assert len(truth) == 700
with ThreadPoolExecutor(max_workers=8) as pool:
    result = list(pool.map(scan, range(len(truth))))
status = json.loads((run / "status.json").read_text())
scored = json.loads((run / "scores.json").read_text())["scores"]
assert sum(row["outcome"] == "correct" for row in result) == scored["correct"]
assert sum(row["outcome"] == "failed" for row in result) == status["failed"]
sys.stdout.buffer.write(gzip.compress(json.dumps({
    "revision": status["revision"], "total": status["total"], "records": result,
}).encode()))
"""

PACKETS = r"""
from tarfile import open as open_tar, TarInfo
import sqlite3
import types
from PIL import Image, ImageDraw, ImageOps

for name, source_text in config["sources"].items():
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source_text, name, "exec"), vars(module))

from replay_core import case_events
from replay_windows import enrich
from audit_site import wire_messages, snapshot_windows, asset_id

def packet(i):
    r, directory = source(i)
    trace = directory / "trace/events.jsonl"
    row = case_events(trace, r, truth[i])
    assert row and row["answer"], (i, "missing scored answer")
    frames = enrich(row, directory, None)
    snapshot_windows(row, directory)
    answer = row["answer"]
    drafts = []
    active_turn = answer["turn"]
    for line in tail(trace):
        if b'"event": "http_request"' not in line[:180]:
            continue
        record = json.loads(line)
        if (record.get("module") == "foreground" and record.get("turn_id") == active_turn
                and record["seq"] < answer["seq"]):
            drafts.append(record)
    actual = max(drafts, key=lambda record: record["seq"])["request"]["messages"]
    bank = []
    lookup = {digest: fid for fid, frame in frames.items() if (digest := asset_id(frame["image"]))}
    indices = wire_messages(actual, bank, {}, frames, lookup)
    packets = [bank[idx] for idx in indices]
    summaries, receipts, shown = {}, {}, set()
    for message in packets:
        if message["role"] not in {"user", "tool"} or not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if part["type"] == "image":
                if part.get("frame"):
                    shown.add(part["frame"])
                continue
            if part["type"] != "text":
                continue
            try:
                envelope = json.loads(part["text"])
            except ValueError:
                continue
            if not isinstance(envelope, dict):
                continue
            for activity in envelope.get("activities", []):
                summaries[activity["id"]] = activity
            for job in envelope.get("jobs", []):
                if job.get("kind") in reads:
                    receipts[job["id"]] = job
    cutoff = max((w["t"] for w in row["windows"] if w.get("rotation")), default=-1)
    keys = ("id", "q", "options", "truth", "pred", "category", "duration", "answer", "question", "calls")
    value = {k: row[k] for k in keys}
    value.update(
        post_read=bool(scan(i)["queued"]), archival_cutoff=cutoff,
        windows=[{k: w[k] for k in ("turn", "t", "range", "status", "snapshot", "frames") if k in w}
                 for w in row["windows"]],
        summaries=list(summaries.values()), returned=list(receipts.values()),
        frames={fid: frame["video_time"] for fid, frame in frames.items() if fid in shown},
        frame_times={fid: frame["video_time"] for fid, frame in frames.items()},
        read_calls=[call for call in scan(i)["queued"]],
        answer_http_seq=max(drafts, key=lambda record: record["seq"])["seq"],
    )
    return value, frames, directory

def sheet(value, frames, directory):
    by_time = {f["video_time"]: ref for ref, f in frames.items()
               if re.fullmatch(r"f\d+", ref) and asset_id(f["image"])}
    valid = sorted(by_time)
    indices = [t for t in valid if t == int(t) and int(t) % config.get("step", 12) == 0]
    if valid and valid[-1] not in indices:
        indices.append(valid[-1])
    cols, w, h = 7, 152, 108
    image = Image.new("RGB", (cols*w, h*((len(indices)+cols-1)//cols)), (22, 28, 27))
    draw = ImageDraw.Draw(image)
    for index, seconds in enumerate(indices):
        ref = by_time[seconds]
        img = frames[ref]["image"]
        with Image.open(directory / "trace" / "assets" / img["sha256"]) as original:
            thumbnail = ImageOps.contain(original.convert("RGB"), (w-2,h-15))
            x, y = index % cols*w, index // cols*h
            image.paste(thumbnail, (x+(w-thumbnail.width)//2,y))
            color = (123,225,175) if ref in value["frames"] else (236,223,196)
            draw.text((x+3,y+h-15),f"{int(seconds)} s  {ref}",fill=color)
    out = BytesIO()
    image.save(out, "JPEG", quality=82)
    return out.getvalue()

def add(archive, name, content):
    tarinfo = TarInfo(name)
    tarinfo.size = len(content)
    archive.addfile(tarinfo, BytesIO(content))

def make(i):
    value, frames, directory = packet(i)
    return i, json.dumps(value, ensure_ascii=False).encode(), sheet(value, frames, directory)

with open_tar(fileobj=sys.stdout.buffer, mode="w|gz") as archive, ThreadPoolExecutor(max_workers=3) as pool:
    for i, data, image in pool.map(make, config["ids"]):
        add(archive, f"{i:04d}.json", data)
        add(archive, f"{i:04d}.jpg", image)
"""


def remote(code, arguments):
    script = f"config = {arguments!r}\n" + BASE + code
    return subprocess.run(
        SSH + ["/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python -B -"],
        input=script.encode("utf-8"), stdout=subprocess.PIPE, check=True,
        timeout=360,
    ).stdout


def census():
    import gzip

    DEST.mkdir(parents=True, exist_ok=True)
    result = json.loads(gzip.decompress(remote(CENSUS, {})))
    dump(DEST / "population.json", result)
    groups = defaultdict(list)
    count = Counter()
    blank = []
    for row in result["records"]:
        group = row["outcome"], bool(row["queued"])
        count[f"{group[0]}:{group[1]}"] += 1
        for kind, matches in row["results"]:
            if matches is not None:
                count["post_retrieve_nonempty" if matches else "post_retrieve_empty"] += 1
        count["post_retrievals"] += row["queued"].count("memory_retrieve")
        if row["outcome"] == "blank":
            blank.append(row)
        if row["id"] not in OLD and row["question"] and row["rotations"]:
            groups[group].append(row["id"])

    rng = Random(2026112004)
    sample = []
    for group, n in [(("wrong", True), 20), (("wrong", False), 20), (("correct", True), 8)]:
        pool = sorted(groups[group])
        sample.extend({"id": i, "outcome": group[0], "post_read": group[1]}
                      for i in rng.sample(pool, min(n, len(pool))))
    target = DEST / "sample.json"
    if target.is_file() and json.loads(target.read_text(encoding="utf8")) != sample:
        raise RuntimeError("Frozen 700-case sample no longer matches")
    dump(target, sample)
    dump(DEST / "blank.json", blank)
    print(json.dumps({"census": count, "revision": result["revision"], "sample": sample}, ensure_ascii=False))


def packets(ids):
    if not ids:
        ids = [row["id"] for row in json.loads((DEST / "sample.json").read_text(encoding="utf8"))]
    code = (HERE / "export.py").read_text(encoding="utf8")
    guard = "    if not calls:\n        return None\n"
    assert code.count(guard) == 1
    sources = {
        "replay_core": code.replace(guard, ""),
        "replay_windows": (HERE / "export_page.py").read_text(encoding="utf8"),
        "audit_site": (HERE / "export_site.py").read_text(encoding="utf8"),
    }
    raw = remote(PACKETS, {"ids": ids, "sources": sources, "step": 12})
    with open_tar(fileobj=BytesIO(raw), mode="r:gz") as archive:
        for item in archive:
            if not re.fullmatch(r"\d{4}\.(json|jpg)", item.name) or not item.isfile():
                raise ValueError("Unexpected audit packet")
            (DEST / item.name).write_bytes(archive.extractfile(item).read())
    print("Prepared", ids)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=("census", "packets"))
    parser.add_argument("ids", type=int, nargs="*")
    args = parser.parse_args()
    if args.action == "census":
        census()
    else:
        packets(args.ids)

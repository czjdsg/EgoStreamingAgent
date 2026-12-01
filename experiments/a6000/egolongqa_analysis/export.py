"""Read the saved EgoLongQA traces and build a compact memory replay dataset."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import gzip
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re
import sys


SHARE = Path("/mnt/lc_share/czj")
RUNS = SHARE / "runs"
FULL = RUNS / "egolongqa-qwen38-27b-all700-20261120"
FIRST = RUNS / "egolongqa-qwen38-27b-first100-20261119"
DATA = SHARE / "benchmarks/EgoLongQA"
ANNOTATIONS = DATA / "egolongqa/wearable_ai_2026_egolongqa_val_700.jsonl"
TOOL = "memory_retrieve"
OPTIONS = re.compile(r"(?<!\S)([A-D])\.\s+")
FRAME = re.compile(r"Frame (\S+), video time ([-.\d]+) s")


def read(path):
    return json.loads(path.read_text())


def relevant_trace(path):
    with path.open("rb") as stream:
        if not path.stat().st_size:
            return False
        with mmap(stream.fileno(), 0, access=ACCESS_READ) as view:
            return (view.find(b'"kind": "memory_retrieve"') >= 0
                    or view.find(b'"module": "memory_retrieve"') >= 0)


def frame_times(ids, times):
    return [times[frame_id] for frame_id in ids if frame_id in times]


def projected_input(turn, envelope, content):
    observed = []
    for part in content:
        if part.get("type") == "text" and (frame := FRAME.fullmatch(part["text"])):
            observed.append([frame[1], float(frame[2])])
    state = {key: envelope[key] for key in ("time", "new_frames", "end_of_stream", "tasks", "user", "active_activity")
             if key in envelope}
    if envelope.get("jobs"):
        state["jobs"] = [{key: job[key] for key in ("id", "kind", "arguments", "status") if key in job}
                         for job in envelope["jobs"]]
    return {"turn": turn, "t": envelope["time"], "state": state, "frames": observed}


def requests_from(path, wanted, result_seq):
    inputs = {}
    receipts = {}
    pending = set(result_seq)
    turns = set(wanted)
    with path.open("rb") as stream:
        for line in stream:
            if b'"event": "foreground_request"' not in line[:190]:
                continue
            event = json.loads(line)
            turn = event["turn_id"]
            if turn not in turns and not (pending and event["seq"] > min(result_seq[job] for job in pending)):
                continue
            message = next((row for row in reversed(event["messages"]) if row["role"] == "user"), None)
            if not message or not isinstance(message["content"], list):
                continue
            content = message["content"]
            text = next((item["text"] for item in content if item["type"] == "text"), "")
            try:
                envelope = json.loads(text)
            except ValueError:
                continue
            if not isinstance(envelope, dict) or "time" not in envelope:
                continue
            if turn in turns:
                inputs[turn] = projected_input(turn, envelope, content)
                turns.remove(turn)
            for job in envelope.get("jobs", []):
                job_id = job.get("id")
                if job_id in pending and event["seq"] > result_seq[job_id]:
                    receipts[job_id] = {"turn": turn, "t": envelope["time"],
                                        "status": job["status"], "arguments": job.get("arguments"),
                                        "result": job.get("result")}
                    pending.remove(job_id)
            if not turns and not pending:
                break
    return inputs, receipts


def entry_view(row, times):
    video = row.get("time", {}).get("video", {})
    item = {key: row[key] for key in ("id", "activity", "place") if key in row}
    if video:
        item["range"] = [video.get("start"), video.get("end")]
    if isinstance(row.get("score"), (float, int)):
        item["score"] = round(row["score"], 4)
    if row.get("field_scores"):
        item["scores"] = {key: round(score, 4) for key, score in row["field_scores"].items()}
    if row.get("interactions"):
        item["interactions"] = [[entry.get("text"), frame_times(entry.get("representative_frame_ids", []), times)]
                                for entry in row["interactions"]]
    if row.get("entities"):
        item["entities"] = [[entity.get("name"), frame_times(entity.get("frame_ids", []), times)]
                            for entity in row["entities"]]
    return item


def case_events(path, record, gold):
    calls = {}
    writes = []
    times = {}
    drafts = {}
    deliveries = []
    raw_writes = {}
    question = None
    markers = (
        b'"event": "job_queued"', b'"event": "memory_raw"', b'"event": "memory_turn_committed"',
        b'"event": "frame_observed"', b'"event": "user_input"', b'"event": "answer_ready"',
        b'"event": "answer_delivered"', b'"event": "worker_result"', b'"event": "worker_error"',
        b'"event": "worker_failed"',
    )
    with path.open("rb") as stream:
        for line in stream:
            if not any(marker in line[:190] for marker in markers):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                if line.endswith(b"\n"):
                    raise
                break
            kind = event["event"]
            turn = event.get("turn_id")
            if kind == "frame_observed":
                times[event["frame"]["id"]] = event["frame"]["video_time"]
            elif kind == "memory_raw":
                raw_writes[turn] = event.get("response")
            elif kind == "memory_turn_committed":
                summary = event.get("records") or {}
                if not isinstance(summary, dict) or summary.get("storage_committed") is not True:
                    continue
                accepted = summary.get("records") or []
                raw = raw_writes.pop(turn, None)
                records = raw.get("records", []) if isinstance(raw, dict) else []
                accepted_ids = {entry.get("activity_id") for entry in accepted}
                activity = [{key: entry[key] for key in ("id", "activity", "place") if key in entry}
                            for entry in records if entry.get("id") in accepted_ids]
                bounds = event.get("memory_update") or {}
                writes.append({"t": event["video_time"], "seq": event["seq"], "turn": turn,
                               "range": [times.get(bounds.get("from_frame")), times.get(bounds.get("through_frame"))],
                               "active": summary.get("active_activity_id"), "activity": activity,
                               "changes": [[entry.get("activity_id"), entry.get("changed_fields", []),
                                            len(entry.get("interaction_ids", [])), len(entry.get("entity_ids", []))]
                                           for entry in accepted]})
            elif kind == "job_queued" and event.get("kind") == TOOL:
                calls[event["id"]] = {"id": event["id"], "seq": event["seq"], "t": event["video_time"],
                                       "turn": turn, "args": event["arguments"],
                                       "prior_writes": len(writes), "after_question": question is not None}
            elif kind in ("worker_result", "worker_error", "worker_failed") and event.get("module") == TOOL:
                call = calls.get(event["job_id"])
                if call is not None:
                    if kind == "worker_result":
                        call["worker"] = event["result"]
                    else:
                        call["error"] = event.get("error_code") or event.get("error") or "worker_failed"
                    call["result_seq"] = event["seq"]
            elif kind == "user_input":
                question = {"t": event["video_time"], "seq": event["seq"], "id": event["input_id"]}
            elif kind == "answer_ready":
                drafts[event["receipt_id"]] = {"t": event["video_time"], "seq": event["seq"], "turn": event["turn_id"],
                                               "text": event["text"], "source": event["source_input_ids"]}
            elif kind == "answer_delivered" and event["receipt_id"] in drafts:
                deliveries.append(drafts[event["receipt_id"]])
    if not calls:
        return None

    inputs, receipts = requests_from(path, [x["turn"] for x in calls.values()],
                                     {job: x.get("result_seq", x["seq"]) for job, x in calls.items()})
    for job_id, call in calls.items():
        worker = call.pop("worker", None)
        receipt = receipts.get(job_id)
        sent = receipt.pop("result", None) if receipt else None
        from_receipt = isinstance(sent, dict) and "total_matches" in sent
        result = sent if from_receipt else worker
        call["input"] = inputs.get(call["turn"])
        call["receipt"] = receipt
        call["result_from_receipt"] = from_receipt
        call["state"] = "returned" if isinstance(result, dict) and "total_matches" in result else "unrecorded"
        if call["state"] == "returned":
            call["matches"] = result["total_matches"]
            call["entries"] = [entry_view(entry, times) for entry in result.get("entries", [])]
            call["truncated"] = bool(result.get("truncated"))
            if isinstance(worker, dict):
                call["cutoff"] = worker.get("observation_cutoff", worker.get("cutoff"))
                call["images"] = bool(worker.get("images_attached"))
                if isinstance(sent, dict) and len(worker.get("entries", [])) != len(sent.get("entries", [])):
                    call["worker_entries"] = len(worker.get("entries", []))
        elif call.get("error") or receipt and receipt["status"] in ("failed", "cancelled"):
            call["state"] = "failed"
        call.pop("result_seq", None)

    choice = record["prediction"]["mcq_answer"]
    outcome = ("correct" if choice == gold["mcq_answer"] else "wrong") if choice in "ABCD" and len(choice) == 1 else "blank"
    if record["status"] != "completed":
        outcome = "failed"
    answer = next((item for item in reversed(deliveries) if question and question["id"] in item["source"]
                   and item["text"].strip() == choice and choice), None)
    parts = OPTIONS.split(gold["mcq_options"])
    choices = [[parts[i], parts[i+1].strip()] for i in range(1, len(parts)-1, 2)]
    if [letter for letter, _ in choices] != list("ABCD"):
        choices = [["", gold["mcq_options"]]]
    return {"id": record["index"], "category": gold["category"], "q": gold["question"], "options": choices,
            "truth": gold["mcq_answer"], "pred": choice, "outcome": outcome, "duration": record.get("duration"),
            "writes": writes, "calls": list(calls.values()), "question": question, "answer": answer,
            "error": record.get("error_code"), "first": path.is_relative_to(FIRST)}


def collect(enrich=None):
    checked = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    labels = ANNOTATIONS.read_bytes()
    assert sha256(labels).hexdigest() == read(DATA / "download-status.json")["annotation_sha256"]
    annotations = [json.loads(line) for line in labels.splitlines() if line.strip()]
    assert read(FULL / "selection.json")["indices"] == list(range(len(annotations)))
    paths = sorted(FULL.glob("cases/*/result.json"))
    first_score = read(FIRST / "scores.json")["scores"]["per_row"]
    first_indices = read(FIRST / "selection.json")["indices"]
    first_matches = {index: row for index, row in zip(first_indices, first_score, strict=True)}
    cases = []
    counts = Counter()
    for result_path in paths:
        record = read(result_path)
        index = record["index"]
        gold = annotations[index]
        assert record["prediction"]["video_path"] == gold["video_path"]
        directory = Path(record["directory"]).resolve()
        assert any(directory.is_relative_to(root / "cases" / f"{index:05d}") for root in (FIRST, FULL))
        trace = directory / "trace/events.jsonl"
        if not trace.is_file():
            counts["missing_trace"] += 1
            continue
        if not relevant_trace(trace):
            assert not record.get("memory", {}).get("retrievals")
            continue
        case = case_events(trace, record, gold)
        if not case:
            assert not record.get("memory", {}).get("retrievals")
            continue
        if index in first_matches:
            official = first_matches[index]
            assert official["video_path"] == gold["video_path"]
            assert official["correct"] == (case["pred"] == case["truth"])
        if enrich:
            enrich(case, directory)
        cases.append(case)
        counts[case["outcome"]] += 1
        for call in case["calls"]:
            counts["calls"] += 1
            counts["before_question"] += not call["after_question"]
            counts["receipts"] += call["receipt"] is not None
            counts["hit_calls"] += bool(call.get("matches"))
            counts["empty_calls"] += call.get("matches") == 0
            counts["before_write"] += call["prior_writes"] == 0
    return {"at": checked, "scored": len(paths), "total": len(annotations), "counts": counts,
            "cases": cases}


def main():
    output = collect()
    payload = json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    sys.stdout.buffer.write(gzip.compress(payload, compresslevel=9, mtime=0))


if __name__ == "__main__":
    main()

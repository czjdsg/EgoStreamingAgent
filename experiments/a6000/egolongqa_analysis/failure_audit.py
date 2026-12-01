"""Freeze and inspect a larger, stratified EgoLongQA trace audit."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from blind_review import DATA, answer_input, case, dump, visible


HERE = Path(__file__).resolve().parent
AUDIT = HERE / "failure-audit"
READS = {"memory_retrieve", "memory_browse", "memory_inspect"}
OLD = {18, 39, 115, 121, 242, 306, 338, 386, 389, 419}


def events(row, after=0):
    return sorted(
        (event for turn in row["trace"] for event in turn.get("events", [])
         if event["seq"] > after), key=lambda event: event["seq"],
    )


def read_calls(row):
    seq = (row.get("question") or {}).get("seq", float("inf"))
    return [
        {"id": turn["id"], "tool": turn["tool"], "arguments": turn["arguments"],
         "time": turn["t"], "post": turn["seq"] > seq, "events": turn["events"]}
        for turn in row["trace"] if turn.get("tool") in READS
    ]


def answer_packet(row):
    messages = answer_input(row)
    packet = visible(row, messages, prompt_required=False)
    cutoff = row["answer"]["t"]
    return {
        "id": row["id"], "q": row["q"], "options": row["options"], "truth": row["truth"],
        "pred": row["pred"], "category": row["category"], "duration": row["duration"],
        "question": row["question"], "answer": row["answer"],
        "post_read": any(item["post"] for item in read_calls(row)),
        "writes": row["writes"],
        "windows": [{key: window[key] for key in ("turn", "range", "t", "snapshot")}
                    for window in row["windows"] if window["t"] <= cutoff],
        "tool_calls": read_calls(row), **packet,
    }


def census():
    counts = Counter()
    controls = []
    pools = defaultdict(list)
    all_cases = []
    for path in sorted(DATA.glob("*.json.gz")):
        row = case(int(path.name[:4]))
        counts[row["outcome"]] += 1
        calls = read_calls(row)
        post = any(item["post"] for item in calls)
        counts[f'{row["outcome"]}|{"post_read" if post else "no_post_read"}'] += 1
        all_cases.append({"id": row["id"], "outcome": row["outcome"], "post_read": post})
        for call in (item for item in row["calls"] if item["after_question"]):
            counts["post_question_retrieve_calls"] += 1
            counts[f'post_retrieve_{call["state"]}'] += 1
            if call.get("matches") is not None:
                counts["post_retrieve_nonempty" if call["matches"] else "post_retrieve_empty"] += 1
        if row["outcome"] in {"blank", "failed"}:
            after = events(row, (row.get("question") or {}).get("seq", 0))
            controls.append({
                "id": row["id"], "outcome": row["outcome"], "post_read": post, "truth": row["truth"],
                "events": [e for e in after if e["kind"] in
                           {"answer_ready", "answer_delivered", "end_of_stream_completed",
                            "foreground_turn_skipped", "foreground_error", "session_closed"}],
                "outputs": [e["response"] for e in after if e["kind"] == "foreground_raw"],
            })
            continue
        if row["id"] in OLD or not row["answer"]:
            continue
        try:
            packet = answer_packet(row)
        except (KeyError, StopIteration, ValueError) as error:
            counts[f"missing_answer_wire:{row['outcome']}"] += 1
            print(f"{row['id']} no answer request: {type(error).__name__}")
            continue
        pools[(row["outcome"], post)].append(packet)
    return counts, controls, pools, all_cases


def prepare():
    AUDIT.mkdir(exist_ok=True)
    counts, blanks, pools, population = census()
    dump(AUDIT / "census.json", dict(counts))
    dump(AUDIT / "blanks.json", blanks)
    dump(AUDIT / "population.json", population)
    rng = Random(2026112002)
    selection = []
    sizes = {"|".join((x, str(y))): len(pool) for (x, y), pool in pools.items()}
    for group, quota in [(("wrong", True), 28), (("wrong", False), 12), (("correct", True), 8)]:
        ordered = sorted(pools[group], key=lambda row: row["id"])
        selection.extend(rng.sample(ordered, min(len(ordered), quota)))
    frozen = [{"id": row["id"], "outcome": "correct" if row["pred"] == row["truth"] else "wrong",
               "post_read": row["post_read"]} for row in selection]
    path = AUDIT / "sample.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != frozen:
        raise RuntimeError("Audit sample changed")
    dump(path, frozen)
    for row in selection:
        dump(AUDIT / f'{row["id"]:04d}.json', row)
    print(json.dumps({"census": dict(counts), "sample_pools": sizes, "sample": frozen}, ensure_ascii=False))


def refs(item):
    return item.get("representative_frame_ids", item.get("frame_ids", []))


def report(numbers):
    for number in numbers:
        row = json.loads((AUDIT / f"{number:04d}.json").read_text(encoding="utf-8"))
        print(f'\n{number:04d} {row["pred"]} → {row["truth"]} | {row["q"]}')
        for label, text in row["options"]:
            print(f"  {label} {text}")
        if row["windows"]:
            print("  archive through", row["windows"][-1]["t"])
            for a in row["windows"][-1]["snapshot"]:
                print(f'  {a["id"]} {a.get("time", {}).get("video", {})}: {a["activity"]}')
                for x in a.get("interactions", []):
                    print(f'    {x["id"]} {",".join(refs(x))} {x["text"]}')
                entities = ", ".join(f'{x["name"]} ({x["id"]}:{"|".join(refs(x))})'
                                     for x in a.get("entities", []))
                if entities:
                    print(f"    entities: {entities}")
        for call in row["tool_calls"]:
            print(f'  {"post" if call["post"] else "pre"} {call["id"]} {call["tool"]} {call["arguments"]}')
        print("  visible summaries:", " | ".join(x["activity"] for x in row["summaries"]))
        for job in row["returned"]:
            if job["kind"] not in READS:
                continue
            value = job.get("result") or {}
            print(f'  visible {job["id"]} {job["kind"]} {job["status"]}: '
                  f'id={value.get("activity") or value.get("entity") or value.get("interaction") or ""}')
            if value.get("frames"):
                print("    frames:", [(x["id"], x.get("video_time")) for x in value["frames"]])
            for entry in value.get("entries", []):
                print(f'    {entry["id"]} {entry["activity"]} | '
                      + " | ".join(x["text"] for x in entry.get("interactions", []))
                      + " // " + ", ".join(x["name"] for x in entry.get("entities", [])))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=("prepare", "report"))
    parser.add_argument("case", type=int, nargs="*")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        report(args.case)

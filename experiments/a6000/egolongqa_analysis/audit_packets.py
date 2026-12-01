"""Print compact evidence for human review without altering classifications."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent / "failure-audit/full"
STOP = set("the a an i did what when where was were which who how of in by to on at from and or as did it they them him her my me its then earlier later first last same had just see saw with before after that this video around there grouped while one both more next other change described visible appeared during immediately took talked looked examined".split())


def terms(value):
    return set(re.findall(r"[a-z0-9][a-z0-9'-]+", value.lower())) - STOP


def brief(row, all_entries):
    options = dict(row["options"])
    key = options.get(row["truth"], "")
    goal, decisive = terms(row["q"]), terms(key)
    distractors = terms(options.get(row["pred"], ""))
    decisive -= distractors & decisive

    def priority(text):
        found = terms(text)
        return 2 * len(found & decisive) + len(found & goal)

    print(f'\n{row["id"]:03d} {row["pred"]}→{row["truth"]}, archive ends {row["archival_cutoff"]:.0f}s')
    print(row["q"])
    for label, option in row["options"]:
        print(f"{label} {option}")
    if row["windows"]:
        snapshot = row["windows"][-1]["snapshot"]
        facts = []
        print("summaries:", " | ".join(
            f'{a["id"]}@{a.get("time", {}).get("video", {}).get("start", ""):.0f} {a["activity"]}'
            for a in snapshot))
        for a in snapshot:
            for x in a.get("interactions", []):
                refs = x.get("representative_frame_ids", [])
                facts.append((priority(x["text"]), a["id"], x["id"], refs, x["text"]))
            for x in a.get("entities", []):
                facts.append((priority(x["name"]), a["id"], x["id"], x.get("frame_ids", []), x["name"]))
        facts.sort(key=lambda f: -f[0])
        for score, parent, child, frames, text in facts if all_entries else facts[:10]:
            if all_entries or score or len(facts) < 7:
                times = ",".join(f'{row["frame_times"].get(f,-1):.0f}' for f in frames)
                print(f" DB {parent}/{child} @{times}: {text}")
    for call in row["calls"]:
        if call["after_question"]:
            print(f' CALL {call["id"]} {call["args"]}')
    for receipt in row["returned"]:
        if receipt.get("status") != "completed":
            continue
        data = receipt.get("result") or {}
        lines = []
        for a in data.get("entries", []):
            lines.append(f'{a.get("id")} {a.get("activity")} | ' + " / ".join(
                [x["text"] for x in a.get("interactions", [])]
                + [x["name"] for x in a.get("entities", [])]))
        for name in ("entity", "interaction", "activity"):
            value = data.get(name)
            if isinstance(value, dict):
                lines.append(f'{name} {value.get("id")} {value.get("name", value.get("text", value.get("activity","")))}')
        if data.get("frames"):
            lines.append("images " + str([(x["id"], x.get("video_time")) for x in data["frames"]]))
        print(f' RECEIPT {receipt["id"]} {receipt["kind"]} {receipt.get("arguments","")} {" | ".join(lines)[:2300]}')
    print(" final historical image times:", sorted(t for t in row["frames"].values() if t is not None and t <= row["archival_cutoff"]))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("case", type=int, nargs="+")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for case in args.case:
        brief(json.loads((ROOT / f"{case:04d}.json").read_text(encoding="utf8")), args.all)

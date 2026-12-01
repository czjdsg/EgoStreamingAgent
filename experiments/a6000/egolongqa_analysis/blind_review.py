"""Extract a blind, answer-time packet and inspect saved evidence after answers are locked."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
import re
import shlex
import subprocess
from tarfile import open as open_tar

from PIL import Image, ImageDraw, ImageFont, ImageOps

from originals import SSH


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "a6000-single-question-site/dist/client/egolongqa/data"
REVIEW = HERE / "blind-ten"
RAW = REVIEW / "frames"
IDENT = re.compile(r"f\d+|image-[a-f0-9]{16}|view_[a-f0-9]{32}")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def case(number):
    return json.loads(gzip.decompress((DATA / f"{number:04d}.json.gz").read_bytes()))


def answer_input(row):
    answer = row["answer"]
    turn = next(item for item in row["trace"] if item.get("turn_id") == answer["turn"]
                and any(e["seq"] == answer["seq"] for e in item.get("events", [])))
    exchanges = [call for attempt in turn["attempts"] for call in attempt.get("http", [])
                 if call.get("response", {}).get("seq", float("inf")) < answer["seq"]]
    wire = max(exchanges, key=lambda item: item["response"]["seq"])
    return [row["messages"][number] for number in wire["messages"]]


def visible(row, messages, prompt_required=True):
    images = []
    texts = []
    envelopes = []
    mem = {}
    summaries = []
    prompt = None
    for message in messages:
        # Assistant turns can contain the evaluated model's tentative or final choice.
        if message["role"] not in {"user", "tool"} or not isinstance(message["content"], list):
            continue
        for part in message["content"]:
            if part["type"] == "image":
                if part.get("frame") and part["frame"] not in images:
                    images.append(part["frame"])
                continue
            if part["type"] != "text":
                continue
            text = part["text"]
            try:
                envelope = json.loads(text)
            except ValueError:
                if not re.fullmatch(r"Frame \S+, video time [-.\d]+ s", text):
                    texts.append(text)
                continue
            if not isinstance(envelope, dict):
                continue
            if "time" in envelope:
                envelopes.append(envelope["time"])
            for entry in envelope.get("user", []):
                if entry.get("id") == row["question"]["id"]:
                    prompt = entry["text"]
            summaries.extend(x for x in envelope.get("activities", []) if x not in summaries)
            for job in envelope.get("jobs", []):
                if job.get("kind") in {"memory_retrieve", "memory_inspect", "memory_index",
                                      "memory_browse", "read_frames", "inspect_frames"}:
                    data = {k: job[k] for k in ("id", "kind", "status", "result") if k in job}
                    if data != mem.get(job["id"]):
                        mem[job["id"]] = data
    if prompt_required:
        if prompt is None or row["q"] not in prompt or len(row["options"]) != 4:
            raise ValueError("No exact user question/choice prompt in final request")
        if any(text not in prompt for _, text in row["options"]):
            raise ValueError("The published choice list differs from the model's input")
    ordered = {ref: row["frame_index"][ref] for ref in images if ref in row["frame_index"]}
    return {"prompt": prompt, "frames": ordered, "summaries": summaries, "returned": list(mem.values()),
            "user_text": texts, "times": envelopes}


def prepare():
    if (REVIEW / "cohort.json").exists():
        raise SystemExit("The blind cohort is already frozen")
    REVIEW.mkdir(exist_ok=True)
    rng = Random(20261120)
    groups = defaultdict(list)
    for path in sorted(DATA.glob("*.json.gz")):
        candidate = case(int(path.name[:4]))
        if (candidate["outcome"] not in {"correct", "wrong"} or candidate["id"] == 524
                or not candidate["answer"] or len(candidate["writes"]) < 2):
            continue
        try:
            packet = visible(candidate, answer_input(candidate))
        except (ValueError, StopIteration):
            continue
        if len(packet["frames"]) < 8 or any(x[1] is None for x in packet["frames"].values()):
            continue
        hits = any(job["kind"] == "memory_retrieve" and
                   (job.get("result") or {}).get("entries") for job in packet["returned"])
        tag = (candidate["outcome"], hits)
        number = candidate["id"]
        record = {"id": number, "question": candidate["q"], "options": candidate["options"],
                  "answer_turn": candidate["answer"]["turn"], "question_time": candidate["question"]["t"],
                  "answer_time": candidate["answer"]["t"], **packet}
        groups[tag].append((candidate["category"], record))
    structure = {("wrong", True): 5, ("wrong", False): 3, ("correct", True): 1, ("correct", False): 1}
    selected = []
    used_categories = set()
    for tag, quota in structure.items():
        pool = groups[tag]
        rng.shuffle(pool)
        for _ in range(quota):
            i = next((i for i, (category, _) in enumerate(pool) if category not in used_categories), 0)
            if not pool:
                raise RuntimeError("Not enough eligible cases in a sampling group")
            category, record = pool.pop(i)
            used_categories.add(category)
            selected.append(record)
    rng.shuffle(selected)
    ids = [x["id"] for x in selected]
    dump(REVIEW / "cohort.json", ids)
    for item in selected:
        dump(REVIEW / f"blind-{item['id']:04d}.json", item)
    print(json.dumps({"ids": ids, "packet_images": [len(x["frames"]) for x in selected],
                      "answer_turns": [x["answer_turn"] for x in selected]}, ensure_ascii=False))


SSH_EXPORT = """
from tarfile import open as open_tar, TarInfo
from io import BytesIO
requested = json.loads(gzip.decompress(sys.stdin.buffer.read()))
with open_tar(fileobj=sys.stdout.buffer, mode="w|") as out:
    for case, selection in requested.items():
        number, files = case_assets((int(case), selection["lookup"]))
        for ref in selection["frames"]:
            path, size, mime = files[ref]
            body = path.read_bytes()
            if len(body) != size or sha256(body).hexdigest() != path.name:
                raise ValueError(f"Archived image mismatch for {number}/{ref}")
            entry = TarInfo(f"{case}/{ref}")
            entry.size = size
            out.addfile(entry, BytesIO(body))
"""


def fetch_frames(maps):
    if not maps:
        return
    payload = {}
    expected = set()
    for number, wanted in maps.items():
        book = case(number)["frame_index"]
        missing = [ref for ref in wanted if IDENT.fullmatch(ref) and not (RAW / f"{number:04d}" / ref).exists()]
        if not missing:
            continue
        slots = {book[ref][1] for ref in missing}
        lookup = {key: value for key, value in book.items() if value[1] in slots}
        label = f"{number:04d}"
        payload[label] = {"lookup": lookup, "frames": missing}
        expected.update(f"{label}/{ref}" for ref in missing)
    if not payload:
        return
    RAW.mkdir(exist_ok=True)
    source = (HERE / "originals_remote.py").read_text(encoding="utf-8").split('\nif __name__')[0] + SSH_EXPORT
    cmd = SSH + ["python3 -B -u -c " + shlex.quote(source)]
    packed = gzip.compress(json.dumps(payload).encode(), compresslevel=3)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as remote:
        remote.stdin.write(packed)
        remote.stdin.close()
        with open_tar(fileobj=remote.stdout, mode="r|") as archives:
            for member in archives:
                if member.name not in expected or not member.isfile():
                    raise ValueError(f"Unexpected image reference {member.name}")
                expected.remove(member.name)
                target = RAW / member.name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(archives.extractfile(member).read())
        if remote.wait() or expected:
            raise ValueError("Some of the exact source frames could not be transferred")


def sheet(number, refs, label):
    width = 240
    height = 184
    cols = 4
    cap = 24
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
    for i in range(0, len(refs), cap):
        chunk = refs[i:i + cap]
        rows = (len(chunk) + cols - 1) // cols
        grid = Image.new("RGB", (width * cols, (height + 23) * rows), "#142221")
        draw = ImageDraw.Draw(grid)
        for n, (ref, t) in enumerate(chunk):
            with Image.open(RAW / f"{number:04d}" / ref) as src:
                small = ImageOps.contain(ImageOps.exif_transpose(src).convert("RGB"), (width, height))
            x = width * (n % cols)
            y = (height + 23) * (n // cols)
            grid.paste(small, (x + (width - small.width) // 2, y))
            draw.text((x + 5, y + height + 2), f"{ref[:15]}   {t:g}s" if t is not None else ref[:28],
                      font=font, fill="#e1efed")
        grid.save(REVIEW / f"{number:04d}-{label}-{i // cap + 1}.jpg", quality=89)


def material():
    ids = read(REVIEW / "cohort.json")
    packets = {i: read(REVIEW / f"blind-{i:04d}.json")["frames"] for i in ids}
    fetch_frames(packets)
    for number, refs in packets.items():
        sheet(number, [(key, value[0]) for key, value in refs.items()], "wire")
    print("Answer-time image references checked:", sum(map(len, packets.values())))


def audit():
    ids = read(REVIEW / "cohort.json")
    lock_file = REVIEW / "locked-answers.json"
    lock = read(lock_file)
    assert set(lock) == {str(i) for i in ids} and all(a["choice"] in "ABCD" and len(a["choice"]) == 1
                                                   for a in lock.values())
    print("Blind answer lock SHA-256", sha256(lock_file.read_bytes()).hexdigest())
    rows = []
    for number in ids:
        row = case(number)
        answer = row["answer"]
        windows = [w for w in row["windows"] if w["seq"] < answer["seq"] and "snapshot" in w]
        trace = [s for s in row["trace"] if s["seq"] < answer["seq"] and s.get("tool", "").startswith("memory_")]
        doc = {
            "id": number, "q": row["q"], "choices": row["options"], "pred": row["pred"],
            "truth": row["truth"], "answer": answer, "question": row["question"],
            "calls": [c for c in row["calls"] if c["seq"] < answer["seq"]],
            "tool_events": trace,
            "windows": [{"turn": w["turn"], "t": w["t"], "range": w.get("range"), "seq": w["seq"],
                         "snapshot": w["snapshot"], "receipt": w.get("receipt")} for w in windows],
        }
        dump(REVIEW / f"audit-{number:04d}.json", doc)
        rows.append({"id": number, "pred": row["pred"], "truth": row["truth"],
                     "mine": lock[str(number)]["choice"], "window_writes": len(windows),
                     "retrieval_calls": len(doc["calls"])})
    print(json.dumps(rows, ensure_ascii=False))


def earlier(number, turn, start, end):
    if not (REVIEW / "locked-answers.json").is_file():
        raise SystemExit("Earlier investigation is available after blind answers are locked")
    row = case(number)
    step = next(s for s in row["trace"] if s.get("turn_id") == turn and s["kind"] in ("memory", "foreground"))
    if step["seq"] >= row["answer"]["seq"]:
        raise ValueError("This turn occurred after the answer")
    ids = {}
    for attempt in step["attempts"]:
        for call in attempt.get("http", []):
            packet = visible(row, [row["messages"][m] for m in call["messages"]], prompt_required=False)
            ids.update(packet["frames"])
    if start != float("-inf") or end != float("inf"):
        ids = {ref: record for ref, record in ids.items()
               if record[0] is not None and start <= record[0] <= end}
    fetch_frames({number: ids})
    label = turn if start == float("-inf") else f"{turn}-{start:g}"
    sheet(number, [(key, value[0]) for key, value in ids.items()], label)
    print(f"{number} {turn}: {len(ids)} images actually sent")


def main():
    parser = ArgumentParser()
    parser.add_argument("action", choices=["prepare", "material", "audit", "earlier"])
    parser.add_argument("case", type=int, nargs="?")
    parser.add_argument("turn", nargs="?")
    parser.add_argument("--start", type=float, default=float("-inf"))
    parser.add_argument("--end", type=float, default=float("inf"))
    args = parser.parse_args()
    if args.action == "earlier":
        earlier(args.case, args.turn, args.start, args.end)
    else:
        globals()[args.action]()


if __name__ == "__main__":
    main()

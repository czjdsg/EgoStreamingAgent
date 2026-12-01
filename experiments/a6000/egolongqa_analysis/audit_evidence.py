"""Export selected observed JPEGs for the private EgoLongQA failure review."""

from collections import defaultdict
from io import BytesIO
import json
from tarfile import open as open_tar

from PIL import Image, ImageDraw, ImageFont, ImageOps

from a6000_failure_audit import DEST, remote


OBSERVED_JPEGS = r"""
from tarfile import open as open_tar, TarInfo

def evidence(item):
    i, requested = item
    _, directory = source(i)
    wanted = {number * 15 for number in requested}
    found = []
    with (directory / "trace/events.jsonl").open("rb") as stream:
        for line in stream:
            if b'"event": "frame_observed"' not in line[:180]:
                continue
            frame = json.loads(line)["frame"]
            ref = frame["id"]
            if re.fullmatch(r"f\d+", ref) and int(ref[1:]) in wanted:
                number = int(ref[1:])
                digest = frame["image"]["sha256"]
                assert re.fullmatch(r"[a-f0-9]{64}", digest)
                found.append((i, number // 15, (directory / "trace/assets" / digest).read_bytes()))
                wanted.discard(number)
                if not wanted:
                    break
    return found

with open_tar(fileobj=sys.stdout.buffer, mode="w|") as archive, ThreadPoolExecutor(max_workers=3) as pool:
    for group in pool.map(evidence, config["seconds"].items()):
        for i, t, img in group:
            member = TarInfo(f"{i:04d}-{t:04d}.jpg")
            member.size = len(img)
            archive.addfile(member, BytesIO(img))
"""


def export(groups):
    seconds = defaultdict(set)
    for case, _, frames in groups:
        seconds[case].update(frames)
    root = DEST / "observed"
    root.mkdir(exist_ok=True)
    uncached = {case: sorted(t for t in times if not (root / f"{case:04d}-{t:04d}.jpg").exists())
                for case, times in seconds.items()}
    uncached = {case: times for case, times in uncached.items() if times}
    if uncached:
        body = remote(OBSERVED_JPEGS, {"seconds": uncached})
        with open_tar(fileobj=BytesIO(body)) as archive:
            for item in archive:
                _, extension = item.name.split(".")
                case, timestamp = item.name.split(".")[0].split("-")
                if not (extension == "jpg" and case.isdigit() and timestamp.isdigit() and item.isfile()):
                    raise ValueError("Unexpected observed frame")
                (root / item.name).write_bytes(archive.extractfile(item).read())

    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
    for case, tag, times in groups:
        packet = json.loads((DEST / f"{case:04d}.json").read_text(encoding="utf-8"))
        answer_times = set(packet["frames"].values())
        written = {packet["frame_times"][fid] for w in packet["windows"] for fid in w["frames"]}
        size = (310, 217)
        cols = min(len(times), 4)
        canvas = Image.new("RGB", (size[0] * cols, size[1] * ((len(times)+cols-1)//cols)), "#192123")
        draw = ImageDraw.Draw(canvas)
        for j, time in enumerate(times):
            x, y = (j % cols)*size[0], (j // cols)*size[1]
            target = root / f"{case:04d}-{time:04d}.jpg"
            if target.is_file():
                with Image.open(target) as img:
                    thumbnail = ImageOps.contain(img.convert("RGB"), (size[0]-2, size[1]-25))
                    canvas.paste(thumbnail, (x+(size[0]-thumbnail.width)//2, y))
            stage = "answer" if time in answer_times else "review" if time in written else "observed"
            draw.text((x+7, y+size[1]-23), f"{case:03d} · {time}s · {stage}", font=font,
                      fill="#7ee1b3" if stage == "answer" else "#f4e5cb")
        canvas.save(root / f"{case:04d}-{tag}.jpg", quality=92)
        print(case, tag, times, flush=True)

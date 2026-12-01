"""Read the exact source videos for the frozen ten-case post-answer review."""

from argparse import ArgumentParser
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import shlex
import subprocess
from tarfile import open as open_tar

from PIL import Image, ImageDraw, ImageFont, ImageOps

from originals import SSH


HERE = Path(__file__).resolve().parent
INPUT = HERE / "blind-ten/cohort.json"
REVIEW = HERE / "blind-ten/source"
NAME = re.compile(r"\d{4}-[a-z0-9_]{1,30}/(?:times\.json|\d{4}\.jpg)")


REMOTE = r"""
from concurrent.futures import ThreadPoolExecutor
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
from tarfile import open as open_tar, TarInfo

root = Path("/mnt/lc_share/czj")
videos = root / "benchmarks/EgoLongQA/egolongqa/val"
records = root / "runs/egolongqa-qwen38-27b-all700-20261120/cases"
ff = root / "streaming-video-repro/tools/bin"
request = json.loads(gzip.decompress(sys.stdin.buffer.read()))


def video(case):
    record = json.loads((records / f"{case:05d}/result.json").read_text())
    name = record["prediction"]["video_path"]
    assert re.fullmatch(r"[A-Za-z0-9_.-]+\.mp4", name) and record["index"] == case
    path = videos / name
    assert path.is_file() and path.resolve().parent == videos.resolve()
    return path


def metadata(case):
    path = video(case)
    raw = subprocess.check_output([str(ff / "ffprobe"), "-v", "error", "-show_entries",
        "format=duration,size,start_time:stream=codec_type,codec_name,r_frame_rate,width,height,index,channels",
        "-of", "json", str(path)], timeout=40)
    return json.loads(raw)


def parts(buffer):
    pos = 0
    while (start := buffer.find(b"\xff\xd8", pos)) != -1:
        end = buffer.find(b"\xff\xd9", start + 2)
        if end < 0:
            raise ValueError("An image from the decoder was cut short")
        pos = end + 2
        yield buffer[start:pos]


def extract(spec):
    case, start, stop, interval, side, tag = spec
    path = video(case)
    cmd = [str(ff / "ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "info",
           "-threads", "2", "-filter_threads", "1"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path), "-map", "0:v:0", "-an"]
    if stop is not None:
        cmd += ["-t", str(stop - start)]
    filters = []
    if interval:
        filters.append("select='isnan(prev_selected_t)+gte(t-prev_selected_t," + str(interval - 0.00005) + ")'")
    if side:
        filters.append(f"scale={side}:{side}:force_original_aspect_ratio=decrease:flags=bicubic")
    filters.append("showinfo")
    cmd += ["-vf", ",".join(filters), "-fps_mode", "passthrough", "-threads", "1",
            "-c:v", "mjpeg", "-q:v", "5" if tag == "overview" else "2", "-f", "image2pipe", "pipe:1"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=420)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace").splitlines()[-1])
    frames = list(parts(r.stdout))
    raw_times = re.findall(rb"\bpts_time:\s*([-+\d.eE]+)", r.stderr)
    times = [round(float(t) + start, 4) for t in raw_times[:len(frames)]]
    if not frames or len(frames) != len(times) or len(raw_times) - len(frames) > 3:
        raise ValueError(f"Could not align source timestamps for {case}/{tag}")
    return f"{case:04d}-{tag}", times, frames


def add(archive, name, data):
    item = TarInfo(name)
    item.size = len(data)
    archive.addfile(item, BytesIO(data))


if request["mode"] == "meta":
    print(json.dumps({case: metadata(case) for case in request["ids"]}, separators=(",", ":")))
else:
    with open_tar(fileobj=sys.stdout.buffer, mode="w|") as archive, ThreadPoolExecutor(max_workers=3) as pool:
        for prefix, times, frames in pool.map(extract, request["clips"]):
            add(archive, prefix + "/times.json", json.dumps(times).encode())
            for i, body in enumerate(frames):
                add(archive, prefix + f"/{i:04d}.jpg", body)
"""


def get(request):
    command = SSH + ["python3 -B -u -c " + shlex.quote(REMOTE)]
    body = gzip.compress(json.dumps(request).encode())
    if request["mode"] == "meta":
        output = subprocess.check_output(command, input=body)
        data = json.loads(output)
        (REVIEW / "metadata.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        for case, item in data.items():
            print(case, item["format"], item["streams"])
        return
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as remote:
        remote.stdin.write(body)
        remote.stdin.close()
        with open_tar(fileobj=remote.stdout, mode="r|") as archive:
            for item in archive:
                if not item.isfile() or not NAME.fullmatch(item.name):
                    raise ValueError("Unexpected source review asset")
                target = REVIEW / item.name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(archive.extractfile(item).read())
        if remote.wait():
            raise RuntimeError("The remote decoder exited before completing the requested clips")


def make_sheets(case, tag):
    folder = REVIEW / f"{case:04d}-{tag}"
    times = json.loads((folder / "times.json").read_text())
    overview = tag == "overview"
    cols, rows, width, height = (8, 6, 150, 146) if overview else (4, 5, 250, 185)
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 13)
    per_sheet = cols * rows
    for group in range(0, len(times), per_sheet):
        selected = times[group:group + per_sheet]
        canvas = Image.new("RGB", (cols * width, ((len(selected) + cols - 1) // cols) * (height + 20)), "#172321")
        draw = ImageDraw.Draw(canvas)
        for n, timestamp in enumerate(selected):
            i = group + n
            with Image.open(folder / f"{i:04d}.jpg") as image:
                small = ImageOps.contain(image.convert("RGB"), (width, height))
            x, y = (n % cols) * width, (n // cols) * (height + 20)
            canvas.paste(small, (x + (width - small.width) // 2, y))
            draw.text((x + 5, y + height), f"{i:03d}    {timestamp:7.2f}s", fill="#e1efed", font=font)
        canvas.save(REVIEW / f"{case:04d}-{tag}-{1 + group // per_sheet}.jpg", quality=90)
    print(f"{case:04d} {tag}: {len(times)} original-source views, {times[0]:g}–{times[-1]:g}s", flush=True)


def specifications(texts, ids):
    for text in texts:
        case, start, end, interval, side, tag = text.split(",")
        spec = int(case), float(start), float(end), float(interval), int(side), tag
        assert spec[0] in ids and 0 <= spec[1] < spec[2] <= 700 and spec[3] >= 0
        assert 0 <= spec[4] <= 4096 and re.fullmatch(r"[a-z0-9_]{1,30}", tag)
        yield spec


def main():
    parser = ArgumentParser()
    parser.add_argument("mode", choices=["meta", "overview", "detail"])
    parser.add_argument("spec", nargs="*")
    args = parser.parse_args()
    ids = json.loads(INPUT.read_text())
    REVIEW.mkdir(exist_ok=True)
    if args.mode == "meta":
        get({"mode": "meta", "ids": ids})
        return
    if args.mode == "overview":
        subset = [int(x) for x in args.spec] if args.spec else ids
        assert set(subset) <= set(ids)
        clips = [(case, 0, None, 4, 150, "overview") for case in subset]
    else:
        clips = list(specifications(args.spec, ids))
    assert clips
    get({"mode": "extract", "clips": clips})
    for case, _, _, _, _, tag in clips:
        make_sheets(case, tag)


if __name__ == "__main__":
    main()

"""Read only the image assets referenced by the published EgoLongQA snapshot."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import sys
from time import sleep, time_ns
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


SHARE = Path("/mnt/lc_share/czj/runs")
FULL = SHARE / "egolongqa-qwen38-27b-all700-20261120"
FIRST = SHARE / "egolongqa-qwen38-27b-first100-20261119"
ORIGIN = "https://a6000-single-question.caizijian56.chatgpt.site"
IMPORT = ORIGIN + "/egolongqa/_original-import/"
PACK_LIMIT = 16 * 1024 * 1024
SHA = re.compile("[a-f0-9]{64}")
FRAME = re.compile(r"f[0-9]+")
MIME_BY_MAGIC = {b"\xff\xd8\xff": "image/jpeg", b"\x89PN": "image/png", b"RIF": "image/webp"}


def case_assets(item):
    number, frames = item
    case_dir = FULL / "cases" / f"{number:05d}"
    result = json.loads((case_dir / "result.json").read_text())
    directory = Path(result["directory"]).resolve()
    roots = (case_dir, FIRST / "cases" / f"{number:05d}")
    if result["index"] != number or not any(root in directory.parents for root in roots):
        raise ValueError(f"Unexpected trace directory for {number}")
    trace = directory / "trace"
    saved = trace / "assets"
    positions = {}
    required = {ref for ref in frames if FRAME.fullmatch(ref)}
    with (trace / "events.jsonl").open("rb") as events:
        for line in events:
            if b'"event": "frame_observed"' not in line[:190]:
                continue
            frame = json.loads(line)["frame"]
            ref = frame["id"]
            if ref not in required:
                continue
            image = frame["image"]
            digest = image["sha256"]
            time, slot = frames[ref]
            if (not SHA.fullmatch(digest) or image["asset"] != "assets/" + digest
                    or frame["video_time"] != time):
                raise ValueError(f"Archived input changed: {number}/{ref}")
            positions[slot] = (saved / digest, image["bytes"], image["mime_type"])
            required.remove(ref)
            if not required:
                break
    if required:
        raise ValueError(f"Frames missing from {number}: {sorted(required)[:4]}")
    prefixes = {ref[len("image-"):]: slot for ref, (_, slot) in frames.items() if ref.startswith("image-")}
    if prefixes:
        for path in saved.iterdir():
            if path.name[:16] not in prefixes or not SHA.fullmatch(path.name):
                continue
            slot = prefixes.pop(path.name[:16])
            with path.open("rb") as source:
                mime = MIME_BY_MAGIC.get(source.read(3))
            if not mime or slot in positions:
                raise ValueError(f"Invalid view asset for {number}/{slot}")
            positions[slot] = (path, path.stat().st_size, mime)
        if prefixes:
            raise ValueError(f"View assets missing from {number}")
    if set(positions) != {value[1] for value in frames.values()}:
        raise ValueError(f"Original manifest mismatch for {number}")
    return number, {ref: positions[value[1]] for ref, value in frames.items()}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def temporary_status(code):
    return code in (301, 302, 303, 307, 308, 408, 425, 429) or 500 <= code < 600


def response_detail(error):
    location = error.headers.get("Location")
    if not location:
        return f"HTTP {error.code}"
    redirect = urlsplit(location)
    return f"HTTP {error.code} redirect to {redirect.hostname or 'same site'}{redirect.path[:120]}"


def send(key, body, token):
    digest = sha256(body).hexdigest()
    headers = {
        "OAI-Sites-Authorization": "Bearer " + token,
        "Content-Type": "application/octet-stream",
        "X-Content-SHA256": digest,
    }
    client = build_opener(NoRedirect())
    for attempt in range(5):
        try:
            request = Request(IMPORT + key, body, headers, method="PUT")
            with client.open(request, timeout=180) as response:
                if response.headers.get("X-Content-SHA256") != digest or response.status not in (200, 201):
                    raise ValueError("Sites did not verify the received bytes")
                return
        except HTTPError as exc:
            if not temporary_status(exc.code) or attempt == 4:
                raise ValueError(f"Upload {key} failed: {response_detail(exc)}") from None
        except (OSError, URLError) as exc:
            if attempt == 4:
                raise ValueError(f"Upload {key} failed: {type(exc).__name__}") from None
        sleep(2 ** attempt)


def upload_pack(task, token):
    key, files = task
    send("pack/" + key, read_pack(files), token)


def read_pack(files):
    pack = bytearray()
    for path, expected in files:
        content = path.read_bytes()
        if len(content) != expected or sha256(content).hexdigest() != path.name:
            raise ValueError(f"Snapshot image is inconsistent: {path.name}")
        pack.extend(content)
    return bytes(pack)


def published(number, index, token):
    own_pack = f"{number:04d}-"
    ref, (_, _, length, mime, digest) = next(
        (item for item in index.items() if item[1][0].startswith(own_pack)), next(iter(index.items())))
    url = ORIGIN + f"/egolongqa/original/{number:04d}/{ref}"
    headers = {"OAI-Sites-Authorization": "Bearer " + token, "Cache-Control": "no-cache"}
    client = build_opener(NoRedirect())
    for attempt in range(6):
        try:
            request = Request(url + f"?verify={time_ns()}", headers=headers)
            with client.open(request, timeout=22) as response:
                frame = response.read(length + 1)
                content_type = response.headers.get_content_type()
                received = sha256(frame).hexdigest()
                if content_type == mime and len(frame) == length and received == digest:
                    return True
                if attempt == 5:
                    raise ValueError(f"Unexpected response for {number}/{ref}: "
                                     f"{content_type} {len(frame)} bytes, expected {mime} {length} bytes; "
                                     f"SHA-256 {received} instead of {digest}")
        except HTTPError as exc:
            if exc.code == 404:
                return False
            if not temporary_status(exc.code) or attempt == 5:
                raise ValueError(f"Could not check original frames for {number}: {response_detail(exc)}") from None
        except OSError:
            if attempt == 5:
                raise
        sleep(2 ** attempt)


def plan_case(number, frames, known):
    index = {}
    packs = []
    for ref, (path, size, mime) in frames.items():
        if path.name not in known:
            if size <= 0 or size > PACK_LIMIT or mime not in MIME_BY_MAGIC.values():
                raise ValueError(f"Unsupported original: {number}/{ref}")
            if not packs or packs[-1][2] + size > PACK_LIMIT:
                packs.append((f"{number:04d}-{len(packs):03d}", [], 0))
            key, files, offset = packs[-1]
            known[path.name] = [key, offset, size, mime, path.name]
            files.append((path, size))
            packs[-1] = (key, files, offset + size)
        index[ref] = known[path.name]
    return index, packs


def main():
    incoming = sys.stdin.buffer
    length = int.from_bytes(incoming.read(4), "big")
    request = json.loads(gzip.decompress(incoming.read(length)))
    cases = [(int(key), refs) for key, refs in request["cases"].items()]
    cases.sort(key=lambda item: (item[0] != 524, item[0]))
    token = request.get("credential")
    relay = request.get("relay")
    shard, shards = request.get("shard", (0, 1))
    totals = {"cases": 0, "frames": 0, "bytes": 0, "unique": 0}
    known = {}
    with ThreadPoolExecutor(max_workers=5) as readers, ThreadPoolExecutor(max_workers=4) as writers:
        for position, (number, frames) in enumerate(readers.map(case_assets, cases)):
            index, packs = plan_case(number, frames, known)
            if token:
                if not published(number, index, token):
                    tasks = [(key, files) for key, files, _ in packs]
                    list(writers.map(lambda task: upload_pack(task, token), tasks))
                    send(f"index/{number:04d}", json.dumps(index, separators=(",", ":")).encode(), token)
                    if not published(number, index, token):
                        raise ValueError(f"The published index could not be read for {number}")
            elif relay and position % shards == shard:
                output = sys.stdout.buffer
                message = {"case": number, "index": index, "packs": [[key, size] for key, _, size in packs]}
                output.write((json.dumps(message, separators=(",", ":")) + "\n").encode())
                output.flush()
                answer = incoming.read(1)
                if answer == b"1":
                    for _, files, _ in packs:
                        output.write(read_pack(files))
                        output.flush()
                elif answer != b"0":
                    raise ValueError("The original-frame transfer closed")
            totals["cases"] += 1
            totals["frames"] += len(index)
            totals["bytes"] += sum(size for _, _, size in packs)
            totals["unique"] = len(known)
            if not relay and (number == 524 or totals["cases"] % (1 if token else 25) == 0):
                print(json.dumps({"case": number, **totals}), flush=True)
    if token and totals["cases"] == 215:
        send("sealed", json.dumps(totals, separators=(",", ":")).encode(), token)
    print(json.dumps({"done": True, **totals}), flush=True)


if __name__ == "__main__":
    main()

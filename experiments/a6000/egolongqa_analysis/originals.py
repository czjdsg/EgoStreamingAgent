"""Send a scoped snapshot manifest to the configured A6000 connection."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
import gzip
import json
from pathlib import Path
import shlex
import subprocess
from threading import Lock
from time import monotonic, sleep

from originals_remote import published, send


HERE = Path(__file__).resolve().parent
SITE = HERE.parent / "a6000-single-question-site" / "dist"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=12", "-o", "ConnectionAttempts=1",
       "-o", "ServerAliveInterval=45", "-o", "ServerAliveCountMax=4", "A6000"]


def relay_originals(command, encoded, token, writers, progress, confirmed):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as ssh:
        try:
            ssh.stdin.write(encoded)
            ssh.stdin.flush()
            while line := ssh.stdout.readline():
                message = json.loads(line)
                if message.get("done"):
                    return message
                number, index, packs = message["case"], message["index"], message["packs"]
                ready = confirmed(number) or published(number, index, token)
                ssh.stdin.write(b"0" if ready else b"1")
                ssh.stdin.flush()
                written = 0
                if not ready:
                    pending = []
                    for key, size in packs:
                        body = ssh.stdout.read(size)
                        if len(body) != size:
                            raise ValueError(f"Incomplete pack for {number}")
                        pending.append(writers.submit(send, "pack/" + key, body, token))
                        written += size
                    for task in pending:
                        task.result()
                    send(f"index/{number:04d}", json.dumps(index, separators=(",", ":")).encode(), token)
                    if not published(number, index, token):
                        raise ValueError(f"The published index could not be read for {number}")
                progress(number, written)
            raise ValueError("The A6000 transfer ended before finishing the snapshot")
        finally:
            ssh.stdin.close()


def encode(payload):
    body = gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), compresslevel=4)
    return len(body).to_bytes(4, "big") + body


def run_relays(command, payload, token, shards):
    started = monotonic()
    saved = set()
    transferred = 0
    lock = Lock()

    def progress(number, written):
        nonlocal transferred
        with lock:
            saved.add(number)
            transferred += written
            print(json.dumps({"case": number, "cases": len(saved), "transferred": transferred,
                              "seconds": round(monotonic() - started)}), flush=True)

    def confirmed(number):
        with lock:
            return number in saved

    def transfer_shard(part, writers):
        body = encode(payload | {"shard": [part, shards]})
        for attempt in range(3):
            try:
                return relay_originals(command, body, token, writers, progress, confirmed)
            except (OSError, ValueError) as error:
                if attempt == 2:
                    raise
                print(f"Transfer {part + 1} retry: {error}", flush=True)
                sleep(10 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=6) as writers, ThreadPoolExecutor(max_workers=shards) as readers:
        tasks = [readers.submit(transfer_shard, part, writers) for part in range(shards)]
        results = [task.result() for task in tasks]
    if any(result != results[0] for result in results) or len(saved) != len(payload["cases"]):
        raise ValueError("The original-frame upload is incomplete")
    completed = results[0]
    if len(saved) == 215:
        final = {k: v for k, v in completed.items() if k != "done"}
        send("sealed", json.dumps(final, separators=(",", ":")).encode(), token)
    print(json.dumps(completed | {"transferred": transferred}), flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--relay", action="store_true")
    parser.add_argument("--shards", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--case", type=int)
    args = parser.parse_args()
    route = (SITE / "client" if (SITE / "client/egolongqa").is_dir() else SITE) / "egolongqa"
    archive = json.loads((route / "archive.json").read_text(encoding="utf-8"))
    cases = {}
    for entry in archive["cases"]:
        case = entry["id"]
        if args.case is not None and args.case != case:
            continue
        raw = (route / "data" / f"{case:04d}.json.gz").read_bytes()
        frames = json.loads(gzip.decompress(raw))["frame_index"]
        cases[case] = {ref: value for ref, value in frames.items() if value[1] is not None}
    if not cases:
        parser.error("no recorded cases matched")
    payload = {"cases": cases, "relay": args.relay}
    if args.relay and not args.publish:
        parser.error("--relay requires --publish")
    token = None
    if args.publish:
        print("Ready for Sites service credential on stdin (input is hidden).", flush=True)
        token = getpass("")
        if not token or len(token) > 8192 or not token.isascii() or any(c.isspace() for c in token):
            parser.error("missing or invalid Sites credential")
        if not args.relay:
            payload["credential"] = token
    program = (HERE / "originals_remote.py").read_text(encoding="utf-8")
    command = SSH + ["python3 -B -u -c " + shlex.quote(program)]
    if args.relay:
        run_relays(command, payload, token, args.shards)
    else:
        raise SystemExit(subprocess.run(command, input=encode(payload)).returncode)


if __name__ == "__main__":
    main()

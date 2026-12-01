"""Retrieve both completed HubEgo profiles and their verified original-frame evidence."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
import time


RUN = '/mnt/lc_share/czj/runs/hubego-27b-20261122-two-people'
PYTHON = '/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python'
REMOTE = r'''
from collections import defaultdict
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import tarfile

import cv2


run = Path(sys.argv[1]).resolve()
source_run = Path(sys.argv[2]).resolve()
spec = importlib.util.spec_from_file_location('hubego_replay', source_run/'hubego-a6000-replay.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
cv2.setNumThreads(2)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def add_data(pack, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    pack.addfile(info, BytesIO(data))


def add_file(pack, path, name):
    path = path.resolve()
    if not path.is_relative_to(run) or not path.is_file():
        raise ValueError(f'unexpected export member {name}')
    pack.add(path, arcname=name)


def original_frames(pack, person, references):
    prefix = f'{person}/original-frames/'
    grouped = defaultdict(list)
    for frame_id, digest in references.items():
        video, index = re.fullmatch(r'(HE-[0-9]+)-f([0-9]+)', frame_id).groups()
        if not re.fullmatch(r'[a-f0-9]{64}', digest):
            raise ValueError('Unexpected frame digest')
        grouped[video].append((int(index), frame_id, digest))

    originals = {}
    samples = set()
    for video, rows in sorted(grouped.items()):
        path = source_run/'videos'/(video + '.mp4')
        capture = cv2.VideoCapture(str(path))
        try:
            def save(row, pixels):
                index, frame_id, digest = row
                jpeg = replay.jpeg_bytes(pixels)
                if sha256(jpeg).hexdigest() != digest:
                    return False
                ok, png = cv2.imencode('.png', pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not ok:
                    raise ValueError('failed to encode original image')
                data = png.tobytes()
                name = frame_id + '.png'
                add_data(pack, prefix + name, data)
                if digest not in samples:
                    add_data(pack, f'{person}/evidence/{digest}.jpg', jpeg)
                    samples.add(digest)
                originals[frame_id] = {'file':name, 'source':path.name, 'frame_index':index, 'sha256':sha256(data).hexdigest(),
                                       'sample_sha256':digest, 'resolution':list(pixels.shape[1::-1])}
                return True

            pending = []
            for row in sorted(rows):
                capture.set(cv2.CAP_PROP_POS_FRAMES, row[0])
                ok, pixels = capture.read()
                if not ok or not save(row, pixels):
                    pending.append(row)
            if pending:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                index = 0
                for row in pending:
                    while index <= row[0] and capture.grab():
                        index += 1
                    ok, pixels = capture.retrieve()
                    if index != row[0] + 1 or not ok or not save(row, pixels):
                        raise ValueError(f'cannot reproduce source image {row[1]}')
        finally:
            capture.release()
    add_data(pack, prefix + 'manifest.json', json.dumps(originals, indent=2).encode()+b'\n')


def person_data(pack, person):
    root = run/person
    audit = root/'profile-audit'
    summary = read(audit/'summary.json')
    if [row['day'] for row in summary['days']] != list(replay.DAYS):
        raise ValueError('expected three finished Codex rollups')
    profile = Path(summary['profile']).resolve()
    if not profile.is_relative_to((audit/'rollup'/'profiles').resolve()):
        raise ValueError('unexpected consolidated profile path')
    add_file(pack, profile, f'{person}/profile.md')
    add_file(pack, audit/'summary.json', f'{person}/summary.json')
    add_file(pack, root/'source-plan.json', f'{person}/source-plan.json')
    if run != source_run:
        add_file(pack, root/'snapshot-hashes.json', f'{person}/snapshot-hashes.json')
    frames = {}
    for row in summary['days']:
        day = row['day']
        folder = audit/day
        entry = Path(row['files']).resolve()
        if entry.parent != folder or not re.fullmatch(r'attempt-[0-9]+', entry.name):
            raise ValueError('unexpected daily audit location')
        for n in ('profile.md','result.json','state.json'):
            add_file(pack, folder/n, f'{person}/{day}/{n}')
        for n in ('prompt.txt','patch.schema.json','profile-patch.json','usage.json','visible-events.jsonl'):
            add_file(pack, entry/n, f'{person}/{day}/{n}')
        inputs = entry/'inputs'
        metadata = read(inputs/'recording.json')
        names = ['recording.json','prior_profile.json','frame_index.jsonl','prior_frame_index.jsonl',
                 *metadata['memory_files'], *metadata['observation_files']]
        for name in names:
            source = (inputs/name).resolve()
            if not source.is_relative_to(inputs):
                raise ValueError('unexpected input file location')
            add_file(pack, source, f'{person}/{day}/inputs/{name}')
        for frame in read(folder/'state.json')['frames'].values():
            frames[frame['frame_id']] = frame['sha256']
    original_frames(pack, person, frames)


with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz', dereference=True) as pack:
    report = read(run/'run-report.json')
    if report['errors'] or not all(report['completed'].values()):
        raise ValueError('the full experiment has not completed')
    add_file(pack, run/'run-report.json', 'run-report.json')
    if run != source_run:
        add_file(pack, run/'hubego-plan.json', 'hubego-plan.json')
    if (run/'verified-config.json').is_file():
        add_file(pack, run/'verified-config.json', 'verified-config.json')
    for person in replay.PEOPLE:
        person_data(pack, person)
'''


def fetch(effort):
    suffix = '' if effort == 'low' else '-'+effort
    source = RUN + suffix
    out = Path(__file__).resolve().parents[1]/'outputs/hubego-100k'/('two-people'+suffix)
    args = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ConnectionAttempts=2',
            '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=8', 'A6000', PYTHON + ' -B - ' + source + ' ' + RUN]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=out) as spool:
        for attempt in range(4):
            result = subprocess.run(args, input=REMOTE.encode(), stdout=spool, stderr=subprocess.PIPE, timeout=1200)
            if result.returncode != 255 or attempt == 3:
                break
            spool.seek(0)
            spool.truncate()
            time.sleep(2 + attempt)
        if result.returncode:
            sys.stderr.write(result.stderr.decode(errors='replace'))
            raise SystemExit(result.returncode)
        spool.seek(0)
        with tarfile.open(fileobj=spool, mode='r:gz') as pack:
            for member in pack:
                path = PurePosixPath(member.name)
                dest = out.joinpath(*path.parts).resolve()
                if not member.isfile() or path.is_absolute() or not dest.is_relative_to(out.resolve()):
                    raise ValueError('unexpected remote export entry')
                data = pack.extractfile(member).read()
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and dest.read_bytes() != data:
                    raise ValueError(f'existing export differs: {path}')
                if not dest.exists():
                    dest.write_bytes(data)
    for manifest in sorted(out.glob('*/original-frames/manifest.json')):
        data = json.loads(manifest.read_text(encoding='utf-8'))
        for row in data.values():
            if hashlib.sha256((manifest.parent/row['file']).read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('original frame changed during transfer')
        print(json.dumps({'directory':str(manifest.parent.parent), 'original_frames':len(data)}, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--medium', action='store_true')
    group.add_argument('--effort', choices=('low','medium','high','xhigh'))
    options = parser.parse_args()
    fetch(options.effort or ('medium' if options.medium else 'low'))

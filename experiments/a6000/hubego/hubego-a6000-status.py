"""Read progress only from the selected HubEgo run on A6000."""

import argparse
import subprocess
import sys
import time


RUN = '/mnt/lc_share/czj/runs/hubego-27b-20261122-two-people'
REMOTE = r'''
import json
from pathlib import Path
import sys
import time


base = Path(sys.argv[1])
watch = sys.argv[2] == 'watch'
efforts = sys.argv[3:]
plan = json.loads((base/'hubego-plan.json').read_text())
high_root = base.with_name(base.name+'-high')


def read(file, default=None):
    try:
        return json.loads(file.read_text())
    except FileNotFoundError:
        return default


def process_args(pid_file):
    try:
        pid = int(pid_file.read_text())
        return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (OSError, ValueError):
        return []


def active(root, effort):
    args = process_args(root/f'{"replay" if effort == "low" else effort}.pid')
    if effort == 'medium':
        return str(root/'hubego-a6000-medium.py').encode() in args
    if effort == 'low':
        return any(arg.endswith(b'/hubego-a6000-replay.py') for arg in args) and str(root).encode() in args
    return str(high_root/'hubego-a6000-effort.py').encode() in args


def status(effort):
    root = base if effort == 'low' else base.with_name(base.name+'-'+effort)
    result = read(root/'run-report.json')
    report = {'download':read(root/'download-report.json'), 'active':not result and active(root,effort),
              'result':result, 'people':{}}
    for person, days in plan['people'].items():
        report['people'][person] = {}
        for day, clips in days.items():
            capture_record = f'{day}.progress.json' if effort == 'low' else f'{day}.capture.json'
            capture = read(root/person/capture_record, {})
            audit = root/person/'profile-audit'/day
            codex = read(audit/'result.json')
            info = {'capture': capture.get('status', 'queued'), 'frames':capture.get('frames',0),
                    'expected':sum(row['frames'] for row in clips), 'turns':capture.get('foreground_turns'),
                    'profile': 'complete' if codex else ('started' if any(audit.glob('attempt-*')) else 'queued')}
            if info['capture'] in ('running','archiving','checkpointing'):
                trace = root/person/'daily'/day/f'sessions/hubego-{person}/events.jsonl'
                if trace.is_file():
                    with trace.open('rb') as stream:
                        info['frames_seen'] = sum(b'"event": "frame_observed"' in row for row in stream)
            if 'error' in capture:
                info['error'] = capture['error']
            if codex:
                info['entries'] = codex['entries']
                info['evidence'] = codex['evidence_frames']
                info['seconds'] = codex['elapsed_seconds']
            report['people'][person][day] = info
    log = root/('medium.log' if effort == 'medium' else 'replay.log')
    if not report['active'] and not report['result'] and log.is_file():
        with log.open('rb') as stream:
            stream.seek(max(0,stream.seek(0,2)-3600))
            report['tail'] = stream.read().decode(errors='replace').splitlines()[-12:]
    return report


batch_script = str(high_root/'hubego-a6000-effort.py').encode()
new_runs = any(effort in ('high','xhigh') for effort in efforts)
last = None
while True:
    reports = {effort:status(effort) for effort in efforts}
    if new_runs:
        batch_active = batch_script in process_args(high_root/'batch.pid')
        report = {'batch_active':batch_active,'runs':reports}
        if not batch_active and not all(row['result'] for row in reports.values()):
            log = high_root/'effort-comparison.log'
            if log.is_file():
                with log.open('rb') as stream:
                    stream.seek(max(0, stream.seek(0,2)-3600))
                    report['tail'] = stream.read().decode(errors='replace').splitlines()[-12:]
        finished = all(row['result'] for row in reports.values()) or not batch_active
    else:
        report = reports[efforts[0]]
        finished = bool(report['result'] or not report['active'])
    snapshot = json.dumps(report, ensure_ascii=False)
    if snapshot != last:
        print(snapshot, flush=True)
        last = snapshot
    if not watch or finished:
        break
    time.sleep(45 if efforts == ['low'] else 20)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--medium', action='store_true')
    group.add_argument('--effort', choices=('low','medium','high','xhigh'), action='append')
    options = parser.parse_args()
    mode = 'watch' if options.watch else 'once'
    efforts = options.effort or (['medium'] if options.medium else ['low'])
    args = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ConnectionAttempts=2',
            '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=8', 'A6000', f'python3 -u -B - {RUN} {mode} '+ ' '.join(efforts)]
    for attempt in range(4):
        result = subprocess.run(args, input=REMOTE.encode())
        if result.returncode != 255 or attempt == 3:
            return result.returncode
        time.sleep(2 + attempt)


if __name__ == '__main__':
    raise SystemExit(main())

"""Run the daily profile writer on completed replay copies and retain its audit inputs."""

from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from unittest.mock import patch

import streaming_agent.profile_consolidation as consolidation
from streaming_agent.consolidated_profile import read_profile
from streaming_agent.daily_recordings import DailyRecording, write_atomic


DAYS = ('2024-05-29', '2024-05-30', '2024-05-31')
PROXY = 'http://127.0.0.1:8990'
VISIBLE_ITEMS = {'command_execution', 'mcp_tool_call', 'error', 'file_change', 'web_search'}


def dump(path, value):
    write_atomic(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def log(event, **data):
    print(json.dumps({'event':event, **data}, ensure_ascii=False), flush=True)


def wait_for_capture(run):
    log('waiting_for_daily_databases')
    while True:
        path = run / 'capture-report.json'
        if path.exists():
            report = read(path)
            if report.get('errors') or set(report['days']) != set(DAYS):
                raise ValueError('Three successfully completed daily stores are required')
            if any(row['status'] != 'completed' or row['frames'] != row['expected_frames']
                   for row in report['days'].values()):
                raise ValueError('An incomplete day cannot be consolidated')
            return report
        pid = int((run/'capture.pid').read_text())
        try:
            active = b'hd_epic_full_replay.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
        except FileNotFoundError:
            active = False
        if not active:
            raise RuntimeError('Replay process exited before writing its completion report')
        time.sleep(15)


def link_file(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        return shutil.copy2(src, dst)
    return dst


def snapshot_day(run, shadow, day, profile_id):
    source = DailyRecording(run, day, profile_id)
    copy = DailyRecording(shadow, day, profile_id)
    with source.lock(), copy.lock():
        source.identity()
        if copy.path.exists():
            if copy.identity() != source.identity():
                raise ValueError('Audit snapshot belongs to another recording')
            return
        staging = copy.root / f'.incoming-{day}-{os.getpid()}'
        shutil.copytree(source.path, staging, copy_function=link_file)
        staging.replace(copy.path)


def measured_codex(workspace, config, audit):
    subprocess_run = subprocess.run
    usage = Counter()
    item_counts = Counter()
    started = time.monotonic()
    (audit/'prompt.txt').write_text(consolidation.PROMPT, encoding='utf-8')
    dump(audit/'patch.schema.json', consolidation.PATCH_SCHEMA)

    def record_events(output):
        with (audit/'visible-events.jsonl').open('a', encoding='utf-8') as stream:
            for position, line in enumerate(output.splitlines(), 1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name, item = event.get('type'), event.get('item', {})
                if name == 'turn.completed':
                    usage.update(event.get('usage', {}))
                elif name == 'item.completed' and item.get('type') in VISIBLE_ITEMS:
                    item_counts[item['type']] += 1
                elif name not in {'error', 'turn.failed'}:
                    if name != 'item.started' or item.get('type') not in VISIBLE_ITEMS:
                        continue
                if item:
                    for field in ('command', 'aggregated_output', 'output'):
                        value = item.get(field)
                        if isinstance(value, str):
                            item[field] = value.replace(str(workspace), '.')
                event['line'] = position
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')

    def run_child(command, **kwargs):
        if 'exec' not in command or '--output-last-message' not in command:
            return subprocess_run(command, **kwargs)
        captured = [*command[:-1], '--json', command[-1]]
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            reply = subprocess_run(captured, **kwargs)
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ''
            record_events(output.decode('utf-8', errors='replace') if isinstance(output, bytes) else output)
            raise
        record_events(reply.stdout)
        if reply.returncode:
            (audit/'error.txt').write_text(reply.stderr[-8192:], encoding='utf-8')
        return reply

    try:
        with patch.object(consolidation.subprocess, 'run', run_child):
            return consolidation.run_codex(workspace, {**config,'timeout_seconds':3600})
    finally:
        dump(audit/'usage.json', {'usage':dict(usage),'items':dict(item_counts),
                                 'elapsed_seconds':round(time.monotonic()-started,2)})
        result = workspace/'profile-patch.json'
        if result.is_file():
            shutil.copyfile(result, audit/'profile-patch.json')


def consolidate_day(root, shadow, day, settings, capture):
    if (root/day/'result.json').is_file():
        return read(root/day/'result.json')
    snapshot_day(root.parent, shadow, day, settings['profile_memory']['profile_id'])
    target = root/day
    target.mkdir(exist_ok=True)
    attempt = target / f'attempt-{len(list(target.glob("attempt-*")))+1:02d}'
    attempt.mkdir()

    def extract(workspace, config):
        shutil.copytree(workspace, attempt/'inputs', copy_function=link_file)
        manifest = read(workspace/'recording.json')
        log('codex_started', day=day, memory_files=len(manifest['memory_files']),
            observation_files=len(manifest['observation_files']), frames=capture['frames'])
        return measured_codex(workspace, config, attempt)

    profile = consolidation.consolidate(shadow, day, settings, extract=extract)
    state = read_profile(profile, settings['profile_memory']['profile_id'])
    shutil.copyfile(profile,target/'profile.md')
    dump(target/'state.json', state)
    published = {'day':day, 'files':str(attempt), 'profile':str(profile), 'entries':len(state['entries']),
                 'evidence_frames':len(state['frames']), **read(attempt/'usage.json')}
    dump(target/'result.json', published)
    log('codex_completed', **published)
    return published


def main(run):
    root = run/'profile-audit'
    shadow = root/'rollup'
    root.mkdir(exist_ok=True)
    with (root/'audit.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capture = wait_for_capture(run)
        with socket.create_connection(('127.0.0.1',8990), timeout=6):
            pass
        os.environ.update({key:PROXY for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY',
                                                'http_proxy','https_proxy','all_proxy')})
        os.environ.update(NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
        settings = read(run/'config.json')
        settings['profile_memory']['directory'] = str(shadow/'profiles')
        days = [consolidate_day(root,shadow,day,settings,capture['days'][day]) for day in DAYS]
        result = {'days':days, 'capture':capture, 'profile':days[-1]['profile']}
        dump(root/'summary.json', result)
        log('audit_complete', days=[row['day'] for row in days], profile=result['profile'])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

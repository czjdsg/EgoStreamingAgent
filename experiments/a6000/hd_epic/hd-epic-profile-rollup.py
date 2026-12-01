"""Consolidate the three HD-EPIC test days with the A6000 Codex and record usage."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import streaming_agent.profile_consolidation as consolidation
from streaming_agent.consolidated_profile import read_profile
from streaming_agent.daily_recordings import write_atomic


DAYS = ('2024-05-29', '2024-05-30', '2024-05-31')
PROXY = 'http://127.0.0.1:8990'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode())


def log(event, **data):
    print(json.dumps({'event': event, **data}, ensure_ascii=False), flush=True)


def closed_trace(run, day):
    path = run / 'daily' / day / 'sessions/p07/events.jsonl'
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if path.is_file():
            with path.open('rb') as f:
                f.seek(max(0, path.stat().st_size - 8192))
                if b'"event": "session_closed"' in f.read():
                    return path
        time.sleep(5)
    raise TimeoutError(f'27B recording did not close for {day}')


def archive_counts(path):
    counter = Counter()
    failures = []
    for row in path.read_text(encoding='utf-8').splitlines():
        value = json.loads(row)
        event = value['event']
        counter[event] += 1
        if event == 'memory_archive_failed':
            failures.append({'turn_id': value.get('turn_id'), 'error': value.get('error')})
    if counter['frame_observed'] != 272 or counter['context_rotated'] != 2:
        raise ValueError('The intended sample was not replayed and rotated twice')
    return {
        'frames': counter['frame_observed'], 'rotations': counter['context_rotated'],
        'activity_archives': counter['memory_archive_committed'],
        'archive_failures': failures, 'http_errors': counter['http_error'],
        'user_inputs': counter['user_input'], 'assistant_deliveries': counter['answer_delivered'],
    }


def sample_memory(workspace, info):
    manifest = read_json(workspace / 'recording.json')
    memory_files = manifest['memory_files']
    observed = manifest['observation_files']
    frames = (workspace / manifest['frame_index']).read_text(encoding='utf-8').splitlines()
    info['input'] = {
        'memory_files': len(memory_files), 'observation_files': len(observed),
        'memory_bytes': sum((workspace / p).stat().st_size for p in memory_files),
        'observation_bytes': sum((workspace / p).stat().st_size for p in observed),
        'frame_index_bytes': (workspace / manifest['frame_index']).stat().st_size,
        'frame_count': len(frames),
    }
    for table, columns in [('am_activities', ('id', 'label', 'start')),
                           ('am_interactions', ('id', 'activity_id', 'text', 'ts'))]:
        file = workspace / 'memory' / f'{table}.jsonl'
        rows = [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()] if file.is_file() else []
        info[table] = len(rows)
        info[f'{table}_examples'] = [{key: row[key] for key in columns} for row in
                                    [row for row in rows if any(word in json.dumps(row).lower()
                                                               for word in ('coffee', 'espresso', 'portafilter'))][:4]]


def run_measured(workspace, config, info):
    underlying_run = subprocess.run

    def run_child(command, **kwargs):
        if 'exec' not in command or '--output-last-message' not in command:
            return underlying_run(command, **kwargs)
        command = [*command[:-1], '--json', command[-1]]
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        started = time.monotonic()
        completed = underlying_run(command, **kwargs)
        info['codex_seconds'] = round(time.monotonic() - started, 1)
        events = []
        for line in completed.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        info['codex_exit'] = completed.returncode
        usage = [event['usage'] for event in events if event.get('type') == 'turn.completed' and 'usage' in event]
        info['usage'] = dict(sum((Counter(item) for item in usage), Counter()))
        info['cli_events'] = dict(Counter(event.get('type', '') for event in events))
        info['codex_commands'] = Counter(event['item'].get('type') for event in events
                                         if event.get('type') == 'item.completed' and 'item' in event)
        if completed.returncode:
            info['failure_event_types'] = [event.get('type') for event in events
                                           if event.get('type') in ('error', 'turn.failed')]
            info['failure_reasons'] = [event.get('message') or event.get('error', {}).get('message')
                                       for event in events if event.get('type') in ('error', 'turn.failed')]
        return completed

    with patch.object(consolidation.subprocess, 'run', run_child):
        return consolidation.run_codex(workspace, {**config, 'timeout_seconds': 900})


def run_day(run, day, settings, reports):
    result_path = reports / f'{day}.json'
    if result_path.is_file() and read_json(result_path).get('published'):
        return read_json(result_path)
    log('waiting_for_recording', day=day)
    info = {'day': day, 'archive': archive_counts(closed_trace(run, day))}

    def extract(workspace, config):
        sample_memory(workspace, info)
        log('codex_started', day=day, input=info['input'])
        save_json(result_path, info)
        try:
            result = run_measured(workspace, config, info)
            info['patch'] = result
            return result
        finally:
            save_json(result_path, info)

    try:
        path = consolidation.consolidate(run, day, settings, extract=extract)
    except Exception as error:
        info['error'] = f'{type(error).__name__}: {error}'
        save_json(result_path, info)
        log('rollup_failed', day=day, error=info['error'], usage=info.get('usage'),
            cli_failures=info.get('failure_reasons'))
        raise
    state = read_profile(path, settings['profile_memory']['profile_id'])
    info.update(published=True, profile=str(path), entries=list(state['entries'].values()),
                evidence_frames=len(state['frames']), day_retired=not (run / 'daily' / day).exists())
    save_json(result_path, info)
    log('rollup_finished', day=day, entries=len(info['entries']), frames=info['evidence_frames'],
        seconds=info.get('codex_seconds'), usage=info.get('usage'), day_retired=info['day_retired'])
    return info


def main(run):
    os.environ.update({key: PROXY for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
                                              'http_proxy', 'https_proxy', 'all_proxy')})
    os.environ.update(NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
    settings = read_json(run / 'config.json')
    reports = run / 'rollups'
    reports.mkdir(exist_ok=True)
    results = [run_day(run, day, settings, reports) for day in DAYS]
    total = dict(sum((Counter(item.get('usage', {})) for item in results), Counter()))
    save_json(reports / 'summary.json', {'days': results, 'usage': total, 'profile': results[-1]['profile']})
    log('completed', days=[item['day'] for item in results], usage=total, profile=results[-1]['profile'])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

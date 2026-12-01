"""Repeat the HubEgo profile consolidation with per-call Codex effort overrides."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


SOURCE = Path('/mnt/lc_share/czj/runs/hubego-27b-20261122-two-people')
MODEL = 'gpt-6.2-sol'
EFFORTS = ('high', 'xhigh')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def log(event, **fields):
    print(json.dumps({'event':event, **fields}, ensure_ascii=False), flush=True)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def effort_args(effort):
    return ['-c', f'model_reasoning_effort={json.dumps(effort)}']


def verify_cli(config, efforts):
    codex = shutil.which(config.get('executable') or 'codex')
    if codex is None:
        raise FileNotFoundError('The A6000 Codex CLI is missing')
    home = Path(config['home']).resolve()
    env = {**os.environ, 'CODEX_HOME': str(home)}
    codex = str(Path(codex).resolve())
    verified = {}
    for effort in (None, *efforts):
        override = [] if effort is None else ['-c', f'model={json.dumps(MODEL)}', *effort_args(effort)]
        with subprocess.Popen([codex, *override, 'app-server'], cwd=SOURCE, env=env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as server:
            pending = b''

            def send(request):
                server.stdin.write(json.dumps({'jsonrpc': '2.0', **request}).encode() + b'\n')
                server.stdin.flush()

            def receive(response_id):
                nonlocal pending
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n', 1)
                        if not line:
                            continue
                        message = json.loads(line)
                        if message.get('id') == response_id:
                            return message['result']
                    ready, _, _ = select.select([server.stdout], [], [], max(0.0, deadline-time.monotonic()))
                    if not ready:
                        break
                    chunk = os.read(server.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    pending += chunk
                raise RuntimeError('Codex app-server did not return its effective settings')

            try:
                send({'id':1, 'method':'initialize', 'params':{'clientInfo':{'name':'hubego-check','version':'1.0.0'}}})
                receive(1)
                send({'method':'initialized'})
                send({'id':2, 'method':'config/read', 'params':{'includeLayers':False}})
                resolved = receive(2)['config']
            finally:
                server.terminate()
                server.wait(timeout=5)
        expected = effort or 'medium'
        if resolved.get('model_reasoning_effort') != expected or (effort and resolved.get('model') != MODEL):
            raise ValueError(f'Codex did not resolve the requested settings for {expected}')
        verified[effort or 'default'] = {'model': resolved.get('model'), 'reasoning_effort':expected}
    return verified


def load_replay():
    spec = importlib.util.spec_from_file_location('hubego_replay', SOURCE/'hubego-a6000-replay.py')
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    return replay


def populate(replay, target, person):
    original = SOURCE / person
    run = target / person
    settings = read(original / 'config.json')
    settings['profile_consolidation']['codex']['model'] = MODEL
    settings['profile_memory']['directory'] = str(run / 'profiles')
    run.mkdir(exist_ok=True)
    replay.write_json(run / 'config.json', settings)
    shutil.copyfile(original / 'source-plan.json', run / 'source-plan.json')
    days = {}
    digests = {}
    daily = run / 'daily'
    daily.mkdir(exist_ok=True)
    for day in replay.DAYS:
        source_day = original / 'daily' / day
        cloned = daily / day
        if not cloned.exists():
            with tempfile.TemporaryDirectory(prefix='.snapshot-', dir=daily) as temp:
                stage = Path(temp) / 'day'
                shutil.copytree(source_day, stage, copy_function=shutil.copy2)
                stage.replace(cloned)
        source_db = source_day / 'memory/evidence.sqlite'
        clone_db = cloned / 'memory/evidence.sqlite'
        digest = sha(source_db)
        if sha(clone_db) != digest:
            raise ValueError(f'Snapshot differs from the source database for {person}/{day}')
        capture = read(original / f'{day}.capture.json')
        if capture['status'] != 'completed' or capture['frames'] != capture['memory']['frames']:
            raise ValueError('Each input database must cover its complete replay')
        capture.update(database=str(clone_db), reused_capture=True)
        replay.write_json(run / f'{day}.capture.json', capture)
        days[day] = capture
        digests[day] = digest
    replay.write_json(run / 'snapshot-hashes.json', digests)
    return run, days, digests


def rollup_day(effort, target, person, day):
    replay = load_replay()
    if target != SOURCE.with_name(SOURCE.name+'-'+effort) or person not in replay.PEOPLE or day not in replay.DAYS:
        raise ValueError('Unexpected HubEgo rollup target')
    run = subprocess.run
    rollup_calls = 0

    def run_with_effort(command, *args, **kwargs):
        nonlocal rollup_calls
        if 'exec' in command and '--output-last-message' in command:
            if '--json' not in command or command[command.index('--model') + 1] != MODEL:
                raise ValueError('The daily rollup must use the audited command and pinned model')
            command = [command[0], *effort_args(effort), *command[1:]]
            rollup_calls += 1
            log('codex_effort_applied', effort=effort, model=MODEL, person=person, day=day)
        return run(command, *args, **kwargs)

    with patch.object(subprocess, 'run', run_with_effort):
        replay.rollup_day(target, person, day)
    if rollup_calls != 1:
        raise ValueError('The daily result must come from one effort-configured Codex call')


def run_person(replay, target, effort, person):
    run, captures, digests = populate(replay, target, person)
    rollups = []
    for day in replay.DAYS:
        result = run / 'profile-audit' / day / 'result.json'
        if not result.exists():
            log('effort_day_started', effort=effort, person=person, day=day, frames=captures[day]['frames'])
            subprocess.run([sys.executable, '-u', '-B', __file__, effort, '--day',
                            str(target), person, day], check=True)
        row = read(result)
        log('effort_day_complete', effort=effort, person=person, day=day, entries=row['entries'],
            evidence=row['evidence_frames'], seconds=row['elapsed_seconds'])
        rollups.append(row)
    for day, digest in digests.items():
        if sha(SOURCE / person / 'daily' / day / 'memory/evidence.sqlite') != digest:
            raise ValueError(f'Original daily memory changed during the comparison: {person}/{day}')
    replay.write_json(run / 'profile-audit' / 'summary.json', {'days':rollups, 'capture':{'days':captures},
                      'profile':rollups[-1]['profile'], 'clock':read(SOURCE/'hubego-plan.json')['clock'],
                      'model':MODEL, 'reasoning_effort':effort, 'baseline':str(SOURCE/person)})
    log('effort_person_complete', effort=effort, person=person, entries=rollups[-1]['entries'],
        evidence=rollups[-1]['evidence_frames'])


def run_effort(replay, effort, verified):
    start = time.monotonic()
    target = SOURCE.with_name(SOURCE.name+'-'+effort)
    target.mkdir(exist_ok=True)
    with (target / f'{effort}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (target / f'{effort}.pid').write_text(str(os.getpid())+'\n', encoding='utf-8')
        replay.write_json(target / 'hubego-plan.json', read(SOURCE / 'hubego-plan.json'))
        replay.write_json(target / 'verified-config.json', verified)
        errors = {}
        completed = dict.fromkeys(replay.PEOPLE, False)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(run_person, replay, target, effort, p):p for p in replay.PEOPLE}
            for future in as_completed(jobs):
                person = jobs[future]
                try:
                    future.result()
                    completed[person] = True
                except Exception as error:
                    errors[person] = f'{type(error).__name__}: {error}'
                    log('effort_failed', effort=effort, person=person, error=errors[person])
        report = {'completed':completed, 'errors':errors, 'model':MODEL, 'reasoning_effort':effort,
                  'source':str(SOURCE), 'reused_daily_memories':6, 'wall_seconds':round(time.monotonic()-start,2)}
        replay.write_json(target / 'run-report.json', report)
        log('effort_run_complete', **report)
    return bool(errors)


def main():
    if sys.argv[1] in EFFORTS and sys.argv[2:3] == ['--day']:
        target, person, day = sys.argv[3:]
        rollup_day(sys.argv[1], Path(target), person, day)
        return 0
    efforts = tuple(sys.argv[1:])
    if not efforts or len(set(efforts)) != len(efforts) or any(e not in EFFORTS for e in efforts):
        raise ValueError('Choose high and/or xhigh for this rerun')
    replay = load_replay()
    base_report = read(SOURCE / 'run-report.json')
    if base_report['errors'] or not all(base_report['completed'].get(p) for p in replay.PEOPLE):
        raise ValueError('Both low-effort baseline runs must be complete')
    config = read(SOURCE/replay.PEOPLE[0]/'config.json')['profile_consolidation']['codex']
    verified = verify_cli(config, efforts)
    log('effort_config_verified', configurations=verified)
    results = [run_effort(replay, effort, verified) for effort in efforts]
    return int(any(results))


if __name__ == '__main__':
    raise SystemExit(main())

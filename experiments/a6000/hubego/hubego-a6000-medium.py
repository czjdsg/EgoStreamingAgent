"""Run the same HubEgo profile consolidation on frozen daily stores at medium effort."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


SOURCE = Path('/mnt/lc_share/czj/runs/hubego-27b-20261122-two-people')
TARGET = SOURCE.with_name(SOURCE.name + '-medium')
MODEL = 'gpt-6.2-sol'
EFFORT = 'medium'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def log(event, **fields):
    print(json.dumps({'event':event, **fields}, ensure_ascii=False), flush=True)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_effort(settings):
    home = Path(settings['profile_consolidation']['codex']['home'])
    selected = tomllib.loads((home / 'config.toml').read_text(encoding='utf-8'))
    profile = selected.get('profiles', {}).get(selected.get('profile'), {})
    if profile.get('model_reasoning_effort', selected.get('model_reasoning_effort')) != EFFORT:
        raise ValueError('The A6000 default must resolve to medium before comparison')


def populate(replay, person):
    original = SOURCE / person
    run = TARGET / person
    settings = read(original / 'config.json')
    check_effort(settings)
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


def run_person(replay, person):
    run, captures, digests = populate(replay, person)
    rollups = []
    for day in replay.DAYS:
        check_effort(read(run / 'config.json'))
        result = run / 'profile-audit' / day / 'result.json'
        if not result.exists():
            log('medium_started', person=person, day=day, frames=captures[day]['frames'])
            subprocess.run([sys.executable, '-u', '-B', str(SOURCE / 'hubego-a6000-replay.py'),
                            str(TARGET), 'rollup', person, day], check=True)
        check_effort(read(run / 'config.json'))
        row = read(result)
        log('medium_day_complete', person=person, day=day, entries=row['entries'],
            evidence=row['evidence_frames'], seconds=row['elapsed_seconds'])
        rollups.append(row)
    for day, digest in digests.items():
        if sha(SOURCE / person / 'daily' / day / 'memory/evidence.sqlite') != digest:
            raise ValueError(f'Original daily memory changed during the comparison: {person}/{day}')
    replay.write_json(run / 'profile-audit' / 'summary.json', {'days':rollups, 'capture':{'days':captures},
                      'profile':rollups[-1]['profile'], 'clock':read(SOURCE/'hubego-plan.json')['clock'],
                      'model':MODEL, 'reasoning_effort':EFFORT, 'baseline':str(SOURCE/person)})
    log('medium_person_complete', person=person, entries=rollups[-1]['entries'], evidence=rollups[-1]['evidence_frames'])


def main():
    load = importlib.util.spec_from_file_location('hubego_replay', SOURCE / 'hubego-a6000-replay.py')
    replay = importlib.util.module_from_spec(load)
    load.loader.exec_module(replay)
    base_report = read(SOURCE / 'run-report.json')
    if base_report['errors'] or not all(base_report['completed'].get(p) for p in replay.PEOPLE):
        raise ValueError('Both low-effort baseline runs must be complete')
    with (TARGET / 'medium.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay.write_json(TARGET / 'hubego-plan.json', read(SOURCE / 'hubego-plan.json'))
        errors = {}
        completed = dict.fromkeys(replay.PEOPLE, False)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(run_person, replay, p):p for p in replay.PEOPLE}
            for future in as_completed(jobs):
                person = jobs[future]
                try:
                    future.result()
                    completed[person] = True
                except Exception as error:
                    errors[person] = f'{type(error).__name__}: {error}'
                    log('medium_failed', person=person, error=errors[person])
        report = {'completed':completed, 'errors':errors, 'model':MODEL, 'reasoning_effort':EFFORT,
                  'source':str(SOURCE), 'reused_daily_memories':6}
        replay.write_json(TARGET / 'run-report.json', report)
        log('medium_run_complete', **report)
        return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())

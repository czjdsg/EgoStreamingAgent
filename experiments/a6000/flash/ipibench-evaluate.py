"""Full-stream offline IPIBench evaluation with any-response-in-window scoring."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parent
STOP = ROOT / 'STOP'


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def emit(event, **fields):
    print(json.dumps({'at':now(), 'event':event, **fields}, ensure_ascii=False), flush=True)


def detach():
    pid_path = ROOT / 'full.pid'
    if pid_path.exists():
        old = pid_path.read_text().strip()
        command = Path(f'/proc/{old}/cmdline')
        if command.exists():
            args = command.read_bytes().split(b'\0')
            if any(arg.endswith(b'/evaluate.py') and Path(arg.decode()).resolve() == Path(__file__).resolve() for arg in args):
                raise SystemExit('An evaluation is already running')
        pid_path.unlink(missing_ok=True)
    if os.fork():
        for _ in range(60):
            if pid_path.exists():
                print('IPIBench evaluation detached; PID:', pid_path.read_text().strip(), flush=True)
                return False
            time.sleep(0.05)
        raise SystemExit('The evaluation did not publish a PID')
    os.setsid()
    if os.fork():
        os._exit(0)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    source = os.open(os.devnull, os.O_RDONLY)
    os.dup2(source, 0)
    os.close(source)
    output = os.open(ROOT/'logs/full.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(output, 1)
    os.dup2(output, 2)
    os.close(output)
    pid_path.write_text(str(os.getpid()) + '\n')
    return True


async def main(args):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, str(ROOT/'harness_snapshot'))
    import httpx
    from streaming_agent.ipibench import run_item
    from streaming_agent.ipibench_scoring import window_hit_prediction, evaluate_window_hits
    import streaming_agent.ipibench as adapter
    assert Path(adapter.__file__).is_relative_to(ROOT/'harness_snapshot')
    items = json.loads((ROOT/'inputs/selected.json').read_text())
    by_id = {item['id']:item for item in items}
    manifest = json.loads((ROOT/'experiment.json').read_text())
    for relative, expected in manifest['source_hashes'].items():
        assert hashlib.sha256((ROOT/'official'/relative).read_bytes()).hexdigest() == expected, relative
    settings = [json.loads((ROOT/f'configs/instance-{index}.json').read_text()) for index in range(3)]
    db = sqlite3.connect(ROOT/'queue.sqlite')
    db.row_factory = sqlite3.Row
    db.execute("UPDATE jobs SET state='pending' WHERE state='running'")
    db.commit()
    active = {}
    started = time.monotonic()
    score_task = None
    last_scored = 0
    client = httpx.AsyncClient(timeout=5, trust_env=False)

    def stop_requested(signum, frame):
        STOP.write_text(now() + '\n')
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    manifest.update(status='running', started_at=now(), pid=os.getpid())
    dump(ROOT/'experiment.json', manifest)

    def persist(status='running'):
        counts = dict(db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state').fetchall())
        running = []
        for key, value in active.items():
            entry = dict(value)
            folder = entry.get('directory')
            if folder:
                path = Path(folder)/'progress.json'
                if path.exists():
                    try:
                        progress = json.loads(path.read_text())
                        observations = progress.get('observations', [])
                        entry.update(observations_done=progress.get('observations_done',0),
                            expected_observations=progress.get('expected_observations'),
                            frames_seen=progress.get('frames_seen',0),
                            inference_seconds=progress.get('inference_seconds',0),
                            last_source_time=observations[-1]['source_time'] if observations else None)
                    except (ValueError,OSError):
                        pass
            running.append({'worker':key, **entry})
        task_counts = {}
        for row in db.execute('SELECT task,state,COUNT(*) AS n FROM jobs GROUP BY task,state'):
            task_counts.setdefault(row['task'], {})[row['state']] = row['n']
        result = {'updated_at':now(), 'status':status, 'pid':os.getpid(), 'task':'ipibench',
            'primary_metric':'any_valid_delivered_response_in_original_window', 'window_radius_seconds':1.0,
            'total_sessions':len(items), 'finished_sessions':counts.get('completed',0)+counts.get('failed',0),
            'completed_sessions':counts.get('completed',0), 'failed_sessions':counts.get('failed',0),
            'pending_sessions':counts.get('pending',0), 'active':running, 'tasks':task_counts,
            'elapsed_seconds':round(time.monotonic()-started,2), 'sample_fps':1, 'input_buffer_frames':1,
            'context_frame_budget':128, 'per_service_concurrency':args.per_service_concurrency,
            'total_concurrency':3*args.per_service_concurrency, 'per_sample_inference_budget_seconds':None}
        dump(ROOT/'full-status.json', result)
        return result

    def score_snapshot(final=False):
        with sqlite3.connect('file:'+str(ROOT/'queue.sqlite')+'?mode=ro', uri=True) as reader:
            attempts = reader.execute("SELECT id,state,directory FROM jobs WHERE state IN ('completed','failed') ORDER BY seq").fetchall()
        if not attempts:
            return None
        groups = defaultdict(list)
        predictions = {}
        for ident, state, folder in attempts:
            item = by_id[ident]
            groups[(item['group'],item['task'])].append(item)
            predictions[ident] = json.loads((Path(folder)/'prediction.json').read_text()) if state == 'completed' else {
                'id':ident, 'task':item['task'], 'events':[], 'question_input_ids':{}}
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        destination = ROOT/'scores'/stamp
        destination.mkdir()
        tasks = {}
        for (group,task), selected in groups.items():
            tasks[task] = evaluate_window_hits(selected, predictions, ROOT/'official/Evaluate', destination/group/task)
        families = {}
        for group in {key[0] for key in groups}:
            values = [result['score'] for result in tasks.values() if result['group']==group]
            families[group] = {'covered_subtasks':len(values), 'macro':sum(values)/3 if len(values)==3 else None}
        result = {'updated_at':now(), 'final':final, 'completed_attempts':len(attempts), 'total_sessions':len(items),
            'primary_metric':'any_valid_delivered_response_in_original_window', 'not_official_first_reply':True,
            'scope':'all selected cases' if final else 'finished-attempt subset; provisional',
            'tasks':tasks, 'families':families,
            'overall_macro':sum(value['score'] for value in tasks.values())/9 if len(tasks)==9 else None,
            'target_hits':sum(value['target_hits'] for value in tasks.values()),
            'target_count':sum(value['target_count'] for value in tasks.values()),
            'outside_window_replies':sum(value['outside_window_replies'] for value in tasks.values()),
            'scoring_policy':str(ROOT/'scoring-policy.json'), 'directory':str(destination)}
        dump(destination/'summary.json', result)
        dump(ROOT/'scores.json', result)
        emit('scores_updated', final=final, cases=len(attempts), overall_macro=result['overall_macro'])
        return result

    async def monitor():
        nonlocal score_task, last_scored
        while True:
            status = persist()
            finished = status['finished_sessions']
            if finished>=last_scored+50 and (score_task is None or score_task.done()):
                if score_task is not None:
                    try:
                        score_task.result()
                    except Exception as error:
                        emit('interim_scoring_error', error_type=type(error).__name__, error=str(error))
                last_scored = finished
                score_task = asyncio.create_task(asyncio.to_thread(score_snapshot,False))
            await asyncio.sleep(15)

    async def ready(replica):
        while not STOP.exists():
            try:
                response = await client.get(f'http://127.0.0.1:{8000+replica}/health')
                response.raise_for_status()
                return True
            except (httpx.HTTPError,OSError):
                await asyncio.sleep(3)
        return False

    def claim(replica, slot):
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("SELECT * FROM jobs WHERE state='pending' ORDER BY seq LIMIT 1").fetchone()
        if row is None:
            db.commit()
            return None
        attempt = row['attempt']+1
        folder = ROOT/'cases'/row['id']/f'attempt-{attempt:03d}'
        db.execute("UPDATE jobs SET state='running',replica=?,slot=?,attempt=?,directory=?,updated_at=? WHERE id=?",
            (replica,slot,attempt,str(folder),now(),row['id']))
        db.commit()
        previous = Path(row['directory'])/'checkpoints/latest.json' if row['directory'] else None
        return by_id[row['id']], folder, previous if previous and previous.exists() else None

    async def worker(replica, slot):
        key = f'{replica}:{slot}'
        while not STOP.exists():
            if not await ready(replica):
                break
            assignment = claim(replica,slot)
            if assignment is None:
                break
            item, folder, checkpoint = assignment
            active[key] = {'id':item['id'], 'group':item['group'], 'subtask':item['task'], 'port':8000+replica,
                           'replica':replica, 'slot':slot, 'directory':str(folder)}
            persist()
            # Retain only observed input fields; reference answers are confined to the scoring side.
            annotation = item['annotation']
            runtime_item = {**{name:item[name] for name in ('id','official_id','group','task','image_directory')},
                'annotation':{name:annotation[name] for name in ('id','task','video_st','video_ed','question')}}
            emit('start_case', id=item['id'], task=item['task'], replica=replica, slot=slot, resumed=checkpoint is not None)
            prediction, report = await run_item(runtime_item, settings[replica], folder,
                timeout=None, resume_from=checkpoint, stop_file=STOP)
            state = report['status']
            if state in ('paused','interrupted'):
                db.execute("UPDATE jobs SET state='pending',updated_at=? WHERE id=?",(now(),item['id']))
                db.commit()
                active.pop(key,None)
                persist('pausing')
                continue
            completed = state=='completed' and report['observations_done']==report['expected_observations']
            scored = prediction if completed else {'id':item['id'], 'events':[], 'question_input_ids':{}}
            native, audit = window_hit_prediction(item, scored, ROOT/'official/Evaluate')
            dump(folder/'window-selection.json',audit)
            dump(folder/'window-projection.json',native)
            result = {'id':item['id'], 'group':item['group'], 'task':item['task'],
                'status':'completed' if completed else 'failed', 'replica':replica, 'slot':slot,
                'frames_seen':report.get('frames_seen',0), 'inference_seconds':report.get('inference_seconds',0),
                'model_calls':report.get('model_calls'), 'delivered_replies':len(prediction.get('events',[])),
                'target_hits':audit['target_hits'], 'target_count':audit['target_count'],
                'outside_window_replies':len(audit['outside_target_windows']),
                'time_windows_containing_a_reply':sum(bool(target['time_candidate_event_indices']) for target in audit['targets']),
                'error':report.get('error'), 'error_code':report.get('error_code')}
            dump(folder/'result.json',result)
            db.execute('UPDATE jobs SET state=?,error=?,updated_at=? WHERE id=?',
                (result['status'],result['error'],now(),item['id']))
            db.commit()
            active.pop(key,None)
            emit('finish_case',**result)
            persist()
    heartbeat = asyncio.create_task(monitor())
    try:
        await asyncio.gather(*(worker(replica,slot) for slot in range(args.per_service_concurrency) for replica in range(3)))
    finally:
        heartbeat.cancel()
        await asyncio.gather(heartbeat,return_exceptions=True)
        await client.aclose()
    if score_task is not None:
        try:
            await score_task
        except Exception as error:
            emit('interim_scoring_error',error_type=type(error).__name__,error=str(error))
    counts = dict(db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state').fetchall())
    final = counts.get('pending',0)+counts.get('running',0)==0
    score = await asyncio.to_thread(score_snapshot,final)
    status = persist('complete' if final else 'paused')
    manifest.update(status=status['status'],updated_at=now(),completed_sessions=status['completed_sessions'],
                    failed_sessions=status['failed_sessions'])
    dump(ROOT/'experiment.json',manifest)
    db.close()
    emit('evaluation_finished',status=status['status'],overall_macro=score.get('overall_macro') if score else None)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-service-concurrency',type=int,default=8)
    parser.add_argument('--daemon',action='store_true')
    args = parser.parse_args()
    if args.per_service_concurrency<1:
        parser.error('Concurrency must be positive')
    if not args.daemon or detach():
        try:
            asyncio.run(main(args))
        except BaseException as error:
            dump(ROOT/'fatal.json',{'at':now(),'error_type':type(error).__name__,'error':str(error)})
            if (ROOT/'full-status.json').exists():
                state=json.loads((ROOT/'full-status.json').read_text())
                state.update(status='failed',fatal_error=str(error),updated_at=now())
                dump(ROOT/'full-status.json',state)
            raise
        finally:
            pid_path=ROOT/'full.pid'
            if pid_path.exists() and pid_path.read_text().strip()==str(os.getpid()):
                pid_path.unlink()

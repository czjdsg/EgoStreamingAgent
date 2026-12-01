"""Run the frozen EgoStreamingAgent on the official EgoProactive validation set."""
from __future__ import annotations

import argparse
import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
TASK = 'egoproactive'


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def emit(event, **data):
    record = {'at': datetime.now(timezone.utc).isoformat(), 'event': event, **data}
    print(json.dumps(record, ensure_ascii=False), flush=True)


def detach(stage):
    pid_path = ROOT / f'{stage}.pid'
    if pid_path.exists():
        pid = pid_path.read_text().strip()
        cmdline = Path(f'/proc/{pid}/cmdline')
        if cmdline.exists() and str(Path(sys.argv[0]).resolve()).encode() in cmdline.read_bytes().split(b'\0'):
            raise SystemExit(f'{stage} evaluation is already running')
        pid_path.unlink()
    if os.fork():
        for _ in range(60):
            if pid_path.exists():
                print('Evaluation detached; PID:', pid_path.read_text().strip(), flush=True)
                return False
            time.sleep(0.05)
        raise SystemExit('Detached evaluation did not publish a PID')
    os.setsid()
    if os.fork():
        os._exit(0)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    source = os.open(os.devnull, os.O_RDONLY)
    os.dup2(source, 0)
    os.close(source)
    output = os.open(ROOT / 'logs' / f'{stage}.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(output, 1)
    os.dup2(output, 2)
    os.close(output)
    pid_path.write_text(str(os.getpid()) + '\n')
    return True


async def main(args):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if args.stage == 'full':
        def services_ready():
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            serving = []
            for replica in range(3):
                name = f'qwen3.8-27b:qwen3.8-27b-{replica:02d}'
                pid = int(subprocess.check_output(['/root/miniforge3/envs/qwen38-vllm/bin/supervisorctl',
                    '-c', '/mnt/lc_share/czj/services/qwen3.8-27b/supervisord.conf', 'pid', name], text=True, timeout=5).strip())
                command = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
                capacity = int(command[command.index('--max-num-seqs') + 1])
                assert capacity >= args.per_service_concurrency and '--enable-prefix-caching' in command
                with opener.open(f'http://127.0.0.1:{8000 + replica}/v1/models', timeout=5) as response:
                    models = json.load(response)
                assert next(item for item in models['data'] if item['id'] == 'qwen3.8-27b')['max_model_len'] == 262144
                serving.append({'replica': replica, 'port': 8000 + replica, 'pid': pid,
                                'max_num_seqs': capacity, 'prefix_cache': True, 'mamba_cache_mode': 'align'})
            return serving
        while True:
            try:
                serving = await asyncio.to_thread(services_ready)
                break
            except Exception as error:
                dump(ROOT / 'full-status.json', {'status': 'waiting_for_services', 'pid': os.getpid(),
                    'updated_at': datetime.now(timezone.utc).isoformat(), 'per_service_concurrency': args.per_service_concurrency,
                    'total_concurrency': 3 * args.per_service_concurrency, 'last_error_type': type(error).__name__})
                await asyncio.sleep(3)
        dump(ROOT / 'serving-profile.json', {'verified_at': datetime.now(timezone.utc).isoformat(), 'services': serving})
        experiment = json.loads((ROOT / 'experiment.json').read_text())
        experiment.update(status='running', full_started_at=datetime.now(timezone.utc).isoformat(), serving_profile=serving)
        dump(ROOT / 'experiment.json', experiment)
    sys.path.insert(0, str(ROOT / 'harness_snapshot'))
    import cv2
    from streaming_agent.settings import resolve_settings
    from streaming_agent.video_sampling import prepare_video
    from streaming_agent.wearable import run_case, official_scores
    import streaming_agent.wearable as harness
    assert Path(harness.__file__).is_relative_to(ROOT / 'harness_snapshot')
    cv2.setNumThreads(1)
    sources = json.loads((ROOT / 'configs/sources.json').read_text())
    annotation = Path(sources['annotation_root']) / TASK / 'wearable_ai_2026_egoproactive_val_700.jsonl'
    rows = [json.loads(line) for line in annotation.read_text().splitlines() if line.strip()]
    experiment = json.loads((ROOT / 'experiment.json').read_text())
    sample_budget = experiment.get('per_sample_inference_budget_seconds', 300)
    assert hashlib.sha256(annotation.read_bytes()).hexdigest() == experiment['annotation_sha256']
    assert hashlib.sha256(Path(sources['official_evaluator']).read_bytes()).hexdigest() == experiment['official_evaluator_sha256']
    indices = [0] if args.stage == 'smoke-cached' else list(range(3)) if args.stage == 'smoke' else list(range(len(rows)))
    destination = ROOT / (args.stage if args.stage != 'full' else 'cases')
    destination.mkdir(exist_ok=True)
    records, active, preparation = {}, {}, {}
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='video-preparation')
    loop = asyncio.get_running_loop()
    settings = [resolve_settings(json.loads((ROOT / f'configs/instance-{index}.json').read_text()), benchmark=TASK)
                for index in range(3)]

    def inference_row(row):
        # Gold answers, annotation dialog, domain and task text never enter inference.
        return {key: row[key] for key in ('video_path', 'query', 'video_intervals')}

    def prepare(index):
        row = rows[index]
        result = prepare_video(sources, TASK, {'video_path': row['video_path']}, experiment['cache'], 1.0)
        return result

    for index in indices:
        preparation[index] = loop.run_in_executor(pool, prepare, index)

    def persist(status='running'):
        completed = sum(record['status'] == 'completed' for record in records.values())
        state = {'updated_at': datetime.now(timezone.utc).isoformat(), 'status': status, 'pid': os.getpid(),
                 'stage': args.stage, 'total_sessions': len(indices), 'finished_sessions': len(records),
                 'completed_sessions': completed, 'failed_sessions': len(records) - completed,
                 'active': copy.deepcopy(active), 'elapsed_seconds': round(time.monotonic() - started, 2),
                 'sample_fps': 1, 'input_buffer_frames': 8, 'context_frame_budget': 128,
                 'per_service_concurrency': args.per_service_concurrency,
                 'total_concurrency': 3 * args.per_service_concurrency,
                 'per_sample_inference_budget_seconds': sample_budget}
        for index, item in state['active'].items():
            progress = destination / Path(item['video_path']).stem / 'progress.json'
            if progress.exists():
                try:
                    current = json.loads(progress.read_text())
                    observations = current.get('observations', [])
                    item.update(observations_finished=len(observations),
                                observations_expected=current.get('expected_observations'),
                                last_video_time=observations[-1]['video_time'] if observations else 0,
                                inference_seconds=current.get('inference_seconds', 0))
                except (OSError, ValueError):
                    pass
        dump(ROOT / f'{args.stage}-status.json', state)
        return state

    async def heartbeat():
        while True:
            persist()
            await asyncio.sleep(15)

    async def worker(replica, slot):
        worker_key = f'{replica}:{slot}'
        assigned = (value for value in indices if value % 3 == replica
                    and (value // 3) % args.per_service_concurrency == slot)
        for index in assigned:
            row = rows[index]
            directory = destination / Path(row['video_path']).stem
            saved = directory / 'result.json'
            if saved.exists():
                records[index] = json.loads(saved.read_text())
                emit('resume_case', index=index, video=row['video_path'], status=records[index]['status'])
                persist()
                continue
            if directory.exists() and (directory / 'report.json').exists():
                # Reuse a fully written smoke result in the full pass without rerunning it.
                raw = json.loads((directory / 'prediction.json').read_text())
                report = json.loads((directory / 'report.json').read_text())
            else:
                if directory.exists() and any(directory.iterdir()):
                    interrupted = ROOT / 'interrupted'
                    interrupted.mkdir(exist_ok=True)
                    shutil.move(str(directory), str(interrupted / (directory.name + '-' + str(time.time_ns()))))
                directory.mkdir(exist_ok=True)
                active[worker_key] = {'index': index, 'video_path': row['video_path'], 'phase': 'preparing',
                                      'port': 8000 + replica, 'slot': slot}
                persist()
                try:
                    prepared = await preparation[index]
                    dump(directory / 'preparation.json', prepared)
                    active[worker_key]['phase'] = 'inference'
                    persist()
                    emit('start_case', index=index, video=row['video_path'], replica=replica)
                    raw, report = await run_case(TASK, inference_row(row), settings[replica], sources, directory, timeout=sample_budget)
                except Exception as error:
                    raw = {'video_path': row['video_path'], 'answers': []}
                    report = {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
                              'error_code': 'preparation_or_runner_error', 'inference_seconds': 0}
                    dump(directory / 'prediction.json', raw)
                    dump(directory / 'report.json', report)
            valid = report['status'] == 'completed' and len(raw.get('answers', [])) == len(row['video_intervals'])
            scored = raw if valid else {'video_path': row['video_path'], 'answers': []}
            dump(directory / 'prediction.scored.json', scored)
            result = {'index': index, 'video_path': row['video_path'], 'replica': replica,
                      'status': 'completed' if valid else 'failed', 'prediction': scored,
                      'inference_seconds': report.get('inference_seconds', 0),
                      'model_calls': report.get('model_calls', 0), 'error': report.get('error'),
                      'error_code': report.get('error_code')}
            dump(saved, result)
            records[index] = result
            active.pop(worker_key, None)
            emit('finish_case', **{key: value for key, value in result.items() if key != 'prediction'})
            persist()

    monitor = asyncio.create_task(heartbeat())
    try:
        await asyncio.gather(*(worker(replica, slot) for replica in range(3)
                               for slot in range(args.per_service_concurrency)))
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        pool.shutdown(wait=True)
    ordered = [records[index] for index in indices]
    predictions = [record['prediction'] for record in ordered]
    prediction_path = ROOT / f'{args.stage}-predictions.jsonl'
    prediction_path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in predictions))
    scores = official_scores(sources, TASK, [rows[index] for index in indices], predictions)
    dump(ROOT / f'{args.stage}-scores.json', scores)
    state = persist('complete')
    state.update(predictions=str(prediction_path), scores=str(ROOT / f'{args.stage}-scores.json'),
                 metrics=scores['scores']['overall'])
    dump(ROOT / f'{args.stage}-status.json', state)
    if args.stage == 'full':
        experiment.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat(),
                          completed_sessions=state['completed_sessions'], failed_sessions=state['failed_sessions'])
        dump(ROOT / 'experiment.json', experiment)
    emit('evaluation_complete', stage=args.stage, metrics=state['metrics'],
         completed_sessions=state['completed_sessions'], failed_sessions=state['failed_sessions'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('smoke', 'smoke-cached', 'full'), required=True)
    parser.add_argument('--daemon', action='store_true')
    parser.add_argument('--per-service-concurrency', type=int, default=8)
    arguments = parser.parse_args()
    if arguments.per_service_concurrency < 1:
        parser.error('--per-service-concurrency must be positive')
    if not arguments.daemon or detach(arguments.stage):
        try:
            asyncio.run(main(arguments))
        except BaseException as error:
            dump(ROOT / f'{arguments.stage}-fatal.json', {'at': datetime.now(timezone.utc).isoformat(),
                'error_type': type(error).__name__, 'error': str(error)})
            raise
        finally:
            pid = ROOT / f'{arguments.stage}.pid'
            if pid.exists() and pid.read_text().strip() == str(os.getpid()):
                pid.unlink()

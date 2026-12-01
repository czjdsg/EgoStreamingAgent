"""Replay every P07 recording through the 27B harness and retain a store per day."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import time

import cv2
import httpx

from hd_epic_sample import (ROOT, VIDEO_ROOT, MODEL, absolute_time, emit,
                            iter_frames, next_batch, write_json)
from flash_evaluate import EMBEDDING, embedding_bridge
from streaming_agent.agent_context import AgentConfig
from streaming_agent.checkpoints import prepare_save
from streaming_agent.daily_recordings import DailyRecording
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.settings import profile_store, resolve_settings
from streaming_agent.wearable import settle
from streaming_agent.workers import Workers


PORTS = dict(zip(('2024-05-29', '2024-05-30', '2024-05-31'), (18136, 18137, 18138)))
CHECKPOINT_FRAMES = 1024


def source_plan():
    manifest = json.loads((VIDEO_ROOT.parent.parent / '.download/manifest.json').read_text())['files']
    original = {Path(row['path']).name: row for row in manifest if row['path'].startswith('video/P07/')}
    days = {date: [] for date in PORTS}
    for line in sorted((VIDEO_ROOT / 'durations.txt').read_text().splitlines()):
        filename, duration_text = line.split()
        tag = Path(filename).stem
        day = datetime.strptime(tag[4:12], '%Y%m%d').date().isoformat()
        entry = original.pop(filename)
        if (VIDEO_ROOT / filename).stat().st_size != entry['size']:
            raise ValueError(f'Source size changed for {filename}')
        source = cv2.VideoCapture(str(VIDEO_ROOT / filename))
        try:
            if not source.isOpened():
                raise ValueError(f'Could not open {filename}')
            fps = source.get(cv2.CAP_PROP_FPS)
            duration = source.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        finally:
            source.release()
        if abs(duration - float(duration_text)) > 1e-5:
            raise ValueError(f'Duration differs from release metadata for {filename}')
        days[day].append({'video': tag, 'seconds': duration, 'frames': math.ceil(duration - 1e-9),
                          'sha256': entry['sha256']})
    if original or [len(clips) for clips in days.values()] != [5, 2, 2]:
        raise ValueError('The full P07 source set is incomplete')
    for clips in days.values():
        for before, after in zip(clips, clips[1:]):
            if absolute_time(before['video'], before['seconds']) > absolute_time(after['video'], 0):
                raise ValueError('Overlapping source recordings need an explicit clock policy')
    return days


def remaining_spans(clips, offset):
    spans = []
    for clip in clips:
        start = min(offset, clip['frames'])
        if start < clip['frames']:
            spans.append((clip['video'], start, clip['frames']))
        offset -= start
    if offset:
        raise ValueError('Saved replay position is beyond the original recordings')
    return spans


def event_totals(session):
    fields = {'frame_observed', 'foreground_request', 'context_rotated', 'memory_turn_committed',
              'memory_window_failed', 'memory_archive_committed', 'memory_archive_failed',
              'memory_archive_finished', 'memory_archive_started', 'worker_result',
              'http_error', 'session_restored'}
    return dict(Counter(event['event'] for event in session.trace.iter_events()
                        if event['event'] in fields))


async def save_progress(session, pointer, day, sent, plan_digest, finalized=False):
    emit('checkpoint_wait', day=day, frames=sent, tail_finalized=finalized)
    await prepare_save(session, wait=True)
    await session.save_checkpoint(pointer, progress={'day': day, 'frames': sent,
                                                     'plan_sha256': plan_digest, 'tail_finalized': finalized})


async def record_day(run, day, clips, settings):
    result_path = run / f'{day}.capture.json'
    progress_path = run / f'{day}.progress.json'
    if result_path.is_file():
        return json.loads(result_path.read_text())
    origin = absolute_time(clips[0]['video'], 0)
    settings = resolve_settings(settings)
    settings['foreground']['base_url'] = f'http://127.0.0.1:{PORTS[day]}/v1'
    settings['runtime']['real_time_origin'] = origin.isoformat()
    config = AgentConfig(**settings['runtime'])
    profiles = profile_store(settings, run / 'profiles')
    recording = DailyRecording(run, day, profiles.profile_id)
    pointer = run / 'checkpoints' / day / 'latest.json'
    expected = sum(clip['frames'] for clip in clips)
    plan_digest = hashlib.sha256(json.dumps(clips, sort_keys=True).encode()).hexdigest()

    with recording.lock():
        recording.check_profile_path(profiles.consolidated_path)
        recording.initialize()
        foreground = ForegroundClient(settings['foreground'])
        workers = Workers(settings, recording.path / 'memory')
        session = Session('p07', foreground, workers, recording.path / 'sessions/p07', config, profiles=profiles)
        started = time.monotonic()
        frames = None
        sent, tail_finalized = 0, False
        report = {'day': day, 'status': 'running', 'port': PORTS[day], 'frames': sent,
                  'expected_frames': expected, 'videos': len(clips),
                  'recorded_seconds': sum(clip['seconds'] for clip in clips)}

        def publish(status):
            report.update(status=status, frames=sent, foreground_turns=session.turn_count,
                          queued_archives=len(session.window_archives),
                          video_time=session.video_time, elapsed_seconds=round(time.monotonic() - started, 1))
            write_json(progress_path, report)

        try:
            if pointer.is_file():
                saved = session.restore_checkpoint(pointer)
                if saved['day'] != day or saved['plan_sha256'] != plan_digest:
                    raise ValueError('Checkpoint belongs to another recording plan')
                sent, tail_finalized = saved['frames'], saved['tail_finalized']
            else:
                await save_progress(session, pointer, day, 0, plan_digest)
            frames = iter_frames(remaining_spans(clips, sent), origin)
            publish('running')
            emit('recording_started', **report)
            while batch := await asyncio.to_thread(next_batch, frames, config.input_buffer_frames):
                next_frame = sent + len(batch)
                await asyncio.wait_for(session.submit(frames=batch, request_id=f'frames-{next_frame}'), 540)
                await settle(session, 540)
                sent = next_frame
                if sent % 64 == 0 or sent == expected:
                    publish('running')
                    emit('progress', **report)
                if sent % CHECKPOINT_FRAMES == 0:
                    publish('checkpointing')
                    await save_progress(session, pointer, day, sent, plan_digest)
                    publish('running')
            if sent != expected or len(session.frame_hashes) != expected:
                raise ValueError('The number of replayed frames differs from the source plan')
            if not tail_finalized:
                publish('archiving')
                if session.window_review is not None:
                    await session.window_review
                camera = session._camera_frame_ids(session.prompt)
                if camera:
                    # A recording day has no terminal benchmark question. Close its
                    # partial window with the same standalone handoff/archive writer.
                    await session._write_window_records(session.prompt, camera, (), session.video_time)
                await save_progress(session, pointer, day, sent, plan_digest, finalized=True)
            report['events'] = event_totals(session)
            with workers.memory.db as db:
                report['memory'] = {
                    name: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                    for name, table in [('activities', 'am_activities'), ('interactions', 'am_interactions'),
                                       ('entities', 'am_entities'), ('vectors', 'am_vectors'), ('frames', 'frames')]
                }
                if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                    raise ValueError('Daily memory database failed its integrity check')
            if report['memory']['frames'] != expected:
                raise ValueError('Daily evidence storage does not cover every replayed frame')
            report['database'] = str(recording.path / 'memory/evidence.sqlite')
            publish('completed')
            write_json(result_path, report)
            emit('recording_complete', **report)
            return report
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
            publish('failed')
            emit('recording_failed', **report)
            raise
        finally:
            if frames is not None:
                frames.close()
            await session.close()
            await workers.close()
            await foreground.close()
            profiles.close()


async def main(run, requested_days):
    cv2.setNumThreads(2)
    plan = await asyncio.to_thread(source_plan)
    write_json(run / 'source-plan.json', plan)
    prior = ROOT / 'runs/hd-epic-p07-profile-z68jdjx9/config.json'
    settings = json.loads(prior.read_text())
    settings['profile_memory'] = {'directory': str(run / 'profiles'), 'profile_id': 'hd-epic-p07-full'}
    counters = Counter()
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(60, connect=8)) as client:
        for day in requested_days:
            models = (await client.get(f'http://127.0.0.1:{PORTS[day]}/v1/models')).raise_for_status().json()
            if MODEL not in {entry['id'] for entry in models['data']}:
                raise RuntimeError(f'27B is unavailable for {day}')
            metrics = (await client.get(f'http://127.0.0.1:{PORTS[day]}/metrics')).raise_for_status().text
            load = [float(x) for x in re.findall(r'^vllm:num_requests_(?:running|waiting)[^\n]* (\S+)$', metrics, re.M)]
            if any(load):
                raise RuntimeError(f'The 27B replica assigned to {day} is busy')
        bridge, base_url = await embedding_bridge(client, counters)
        try:
            probe = await client.post(base_url + '/embeddings', json={
                'model': EMBEDDING, 'messages': [[
                    {'role': 'system', 'content': [{'type': 'text', 'text': "Represent the user's input."}]},
                    {'role': 'user', 'content': [{'type': 'text', 'text': 'P07 memory index health check.'}]},
                ]],
            })
            vector = probe.raise_for_status().json()['data'][0]['embedding']
            if len(vector) != 4096:
                raise ValueError('Embedding health check has an unexpected dimension')
            settings['embedding'] = {'base_url': base_url, 'model': EMBEDDING}
            write_json(run / 'config.json', settings)
            emit('ready', model=MODEL, sampling_fps=1, batch=8, window=128, embedding_dim=len(vector),
                 expected_frames={day:sum(clip['frames'] for clip in plan[day]) for day in requested_days})
            results = await asyncio.gather(*(record_day(run, day, plan[day], settings) for day in requested_days),
                                            return_exceptions=True)
        finally:
            await bridge.cleanup()
    others = {day: str(value) for day,value in zip(requested_days,results) if isinstance(value,BaseException)}
    completed = {file.name.removesuffix('.capture.json'): json.loads(file.read_text())
                 for file in run.glob('2024-*.capture.json')}
    final = {'days': completed, 'embedding_requests': dict(counters), 'errors': others}
    write_json(run / 'capture-report.json', final)
    emit('capture_finished', **final)
    return bool(others)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--day', choices=PORTS, action='append')
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.run.resolve(), args.day or list(PORTS))))

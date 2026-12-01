"""Replay three small HD-EPIC days through the current harness on A6000."""

import asyncio
import base64
from collections import Counter
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import cv2
import httpx

from streaming_agent.agent_context import AgentConfig
from streaming_agent.daily_recordings import DailyRecording, write_atomic
from streaming_agent.foreground import ForegroundClient
from streaming_agent.settings import profile_store, resolve_settings
from streaming_agent.runtime import Session
from streaming_agent.types import Frame
from streaming_agent.wearable import settle
from streaming_agent.workers import Workers


ROOT = Path('/mnt/lc_share/czj')
VIDEO_ROOT = ROOT / 'benchmarks/HD-EPIC/video/P07'
MODEL = 'qwen3.8-27b'
TIMEZONE = 'Asia/Shanghai'
PLANS = {
    '2024-05-29': (18136, [('P07-20240529-102652', 660, 932)]),
    '2024-05-30': (18137, [('P07-20240530-102543', 1491, 1683), ('P07-20240530-111344', 0, 80)]),
    '2024-05-31': (18138, [('P07-20240531-101357', 2303, 2575)]),
}


def emit(event, **data):
    print(json.dumps({'event': event, **data}, ensure_ascii=False), flush=True)


def write_json(path, data):
    write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode())


def absolute_time(video, second):
    start = datetime.strptime(video.removeprefix('P07-'), '%Y%m%d-%H%M%S')
    return start.replace(tzinfo=ZoneInfo(TIMEZONE)) + timedelta(seconds=second)


def iter_frames(spans, origin):
    for video, start, end in spans:
        capture = cv2.VideoCapture(str(VIDEO_ROOT / f'{video}.mp4'))
        try:
            if not capture.isOpened():
                raise ValueError(f'Cannot open {video}')
            fps = capture.get(cv2.CAP_PROP_FPS)
            cursor = math.floor(start * fps + 1e-9)
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, cursor):
                raise ValueError(f'Cannot seek to {start}s in {video}')
            for second in range(start, end):
                index = math.floor(second * fps + 1e-9)
                while cursor <= index:
                    if not capture.grab():
                        raise ValueError(f'Cannot decode {video} at source frame {index}')
                    cursor += 1
                ok, pixels = capture.retrieve()
                if not ok:
                    raise ValueError(f'Cannot read {video} at source frame {index}')
                height, width = pixels.shape[:2]
                scale = min(1.0, math.sqrt(262144 / (height * width)))
                if scale < 1:
                    pixels = cv2.resize(pixels, (round(width * scale), round(height * scale)))
                ok, image = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError(f'Cannot encode {video} at source frame {index}')
                capture_time = absolute_time(video, second)
                yield Frame(f'{video}-f{index}', (capture_time - origin).total_seconds(),
                            'data:image/jpeg;base64,' + base64.b64encode(image).decode(),
                            index, capture_time.isoformat())
        finally:
            capture.release()


def next_batch(frames, limit):
    from itertools import islice

    return list(islice(frames, limit))


async def run_day(run_dir, day, settings, spec):
    port, spans = spec
    origin = absolute_time(spans[0][0], spans[0][1])
    settings = resolve_settings(settings)
    settings['foreground']['base_url'] = f'http://127.0.0.1:{port}/v1'
    settings['runtime']['real_time_origin'] = origin.isoformat()
    config = AgentConfig(**settings['runtime'])
    profiles = profile_store(settings, run_dir / 'profiles')
    recording = DailyRecording(run_dir, day, profiles.profile_id)
    with recording.lock():
        recording.check_profile_path(profiles.consolidated_path)
        if recording.manifest.exists():
            raise ValueError(f'Use a fresh recording day for {day}')
        recording.initialize()
        foreground = ForegroundClient(settings['foreground'])
        workers = Workers(settings, recording.path / 'memory')
        session = Session('p07', foreground, workers, recording.path / 'sessions/p07', config, profiles=profiles)
        frames = iter_frames(spans, origin)
        count, diagnostics = 0, []
        started = time.monotonic()
        try:
            emit('recording_started', day=day, port=port, spans=spans, origin=origin.isoformat())
            while batch := await asyncio.to_thread(next_batch, frames, config.input_buffer_frames):
                count += len(batch)
                await asyncio.wait_for(session.submit(frames=batch, request_id=f'frames-{count}'), 480)
                await settle(session, 480)
                status = session.last_decision.get('status')
                if status != 'ok':
                    diagnostics.append({'at_frame': count, 'status': status,
                                        'code': session.last_decision.get('error_code')})
                if count % 32 == 0 or count == 272:
                    emit('progress', day=day, frames=count, turns=session.turn_count,
                         elapsed_seconds=round(time.monotonic() - started, 1))
            if count != 272 or not await session.wait_idle(480):
                raise RuntimeError('Replay was incomplete or the last archive did not finish')
            events = list(session.trace.iter_events())
            counts = Counter(row['event'] for row in events)
            result = {'day': day, 'frames': count, 'turns': session.turn_count, 'events': dict(counts),
                      'format_diagnostics': diagnostics, 'wall_seconds': round(time.monotonic() - started, 2)}
            write_json(run_dir / f'{day}.capture.json', result)
            emit('recording_complete', **result)
            return result
        finally:
            frames.close()
            await session.close()
            await workers.close()
            await foreground.close()
            profiles.close()


async def main(run_dir):
    cv2.setNumThreads(2)
    settings = json.loads((ROOT / 'runs/egolongqa-qwen38-27b-all700-20261120/base-config.json').read_text())
    for field in ('benchmark', 'background', 'transcription', 'embedding'):
        settings.pop(field, None)
    for field in ('task_instructions', 'system_prompt'):
        settings['foreground'].pop(field, None)
    settings['runtime'].pop('benchmark_time_origin', None)
    settings['foreground'].update(model=MODEL, transport_attempts=3)
    settings['runtime'].update(
        visual_memory_enabled=True, profile_memory_enabled=True, hierarchical_memory_enabled=True,
        structured_handoff_enabled=True, split_window_memory=True, memory_on_rotation=True,
        input_buffer_frames=8, context_frame_budget=128, rgb_filter_enabled=False,
        real_time_enabled=True, real_time_injection=True, real_time_source='simulated',
        real_time_timezone=TIMEZONE, model_timeout=420, worker_timeout=420,
    )
    settings['profile_memory'] = {'directory': str(run_dir / 'profiles'), 'profile_id': 'hd-epic-p07'}
    settings['profile_consolidation'] = {'codex': {
        'executable': str(ROOT / 'envs/ppt-rl-a6000/codex-cli/node_modules/@openai/codex-linux-x64/'
                                 'vendor/x86_64-unknown-linux-musl/bin/codex'),
        'home': str(ROOT / '.codex'), 'timeout_seconds': 120,
    }}
    async with httpx.AsyncClient(trust_env=False, timeout=8) as client:
        for port, _ in PLANS.values():
            models = (await client.get(f'http://127.0.0.1:{port}/v1/models')).raise_for_status().json()
            if MODEL not in {entry['id'] for entry in models['data']}:
                raise RuntimeError(f'27B is not available on port {port}')
        try:
            embedding = {'base_url': 'http://127.0.0.1:18112/v1', 'model': 'qwen3-embedding-8b'}
            result = await client.post(embedding['base_url'] + '/embeddings',
                                       json={'model': embedding['model'], 'input': 'Health check'})
            if result.is_success and result.json()['data'][0]['embedding']:
                settings['embedding'] = embedding
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            pass
    write_json(run_dir / 'config.json', settings)
    write_json(run_dir / 'source-spans.json', PLANS)
    emit('ready', model=MODEL, archive='split', embedding=bool(settings.get('embedding')), fps=1, batch=8)
    outcomes = await asyncio.gather(*(run_day(run_dir, day, settings, spec) for day, spec in PLANS.items()),
                                    return_exceptions=True)
    report = {'days': {day: {'error': f'{type(result).__name__}: {result}'}
                       if isinstance(result, BaseException) else result
                       for day, result in zip(PLANS, outcomes)}}
    write_json(run_dir / 'capture-report.json', report)
    emit('capture_finished', **report)
    return any(isinstance(result, BaseException) for result in outcomes)


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main(Path(sys.argv[1]).resolve())))

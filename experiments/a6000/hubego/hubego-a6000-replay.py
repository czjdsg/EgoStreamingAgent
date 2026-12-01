"""Replay two HubEgo contributors through the pinned P07 capture and rollup code."""

import asyncio
import base64
from collections import Counter
from datetime import datetime, timedelta
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import sys

import cv2
import httpx


BASELINE = Path('/mnt/lc_share/czj/runs/hd-epic-p07-full27b-0_3eo_g0')
PEOPLE = ('40240bab613ce98b', '41fd66e84b631245')
DAYS = ('2026-11-09', '2026-11-10', '2026-11-11')
PORTS = {18136: [(PEOPLE[0], DAYS[0]), (PEOPLE[1], DAYS[2])],
         18137: [(PEOPLE[1], DAYS[0]), (PEOPLE[0], DAYS[1])],
         18138: [(PEOPLE[0], DAYS[2]), (PEOPLE[1], DAYS[1])]}
sys.path.insert(0, str(BASELINE))

from flash_evaluate import EMBEDDING, embedding_bridge
from hd_epic_sample import MODEL, emit, write_json
from streaming_agent.types import Frame


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jpeg_bytes(pixels):
    height, width = pixels.shape[:2]
    scale = min(1.0, math.sqrt(262144 / (height * width)))
    if scale < 1.0:
        pixels = cv2.resize(pixels, (round(width * scale), round(height * scale)))
    ok, image = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError('could not encode a replay frame')
    return image.tobytes()


def validate_sources(root, plan):
    if set(plan['people']) != set(PEOPLE) or any(tuple(group) != DAYS for group in plan['people'].values()):
        raise ValueError('source plan is missing one of the six person-days')
    clips = [clip for days in plan['people'].values() for group in days.values() for clip in group]
    downloaded = read(root / 'download-report.json')
    if (downloaded['revision'] != plan['revision'] or downloaded['videos'] != len(clips)
            or downloaded['bytes'] != sum(clip['video_bytes'] for clip in clips)):
        raise ValueError('download manifest does not cover the capture plan')
    for clip in clips:
        video = root / 'videos' / (clip['video'] + '.mp4')
        if video.stat().st_size != clip['video_bytes']:
            raise ValueError(f"incomplete video {clip['video']}")
        capture = cv2.VideoCapture(str(video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not capture.isOpened() or not fps or math.floor((clip['frames'] - 1) * fps) >= count:
                raise ValueError(f"unable to decode planned samples from {clip['video']}")
        finally:
            capture.release()


def replay_module(root, person, day, port, clips):
    spec = importlib.util.spec_from_file_location(f'hubego_{person}_{day}', BASELINE / 'hd_epic_full_replay.py')
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.PORTS = {day: port}
    starts = {clip['video']: datetime.fromisoformat(clip['replay_start']) for clip in clips}

    def absolute_time(video, second):
        return starts[video] + timedelta(seconds=second)

    def iter_frames(spans, origin):
        for video, begin, end in spans:
            capture = cv2.VideoCapture(str(root / 'videos' / f'{video}.mp4'))
            try:
                if not capture.isOpened():
                    raise ValueError(f'cannot open {video}')
                fps = capture.get(cv2.CAP_PROP_FPS)
                cursor = math.floor(begin * fps + 1e-9)
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, cursor):
                    raise ValueError(f'cannot seek to {begin}s in {video}')
                for second in range(begin, end):
                    index = math.floor(second * fps + 1e-9)
                    while cursor <= index:
                        if not capture.grab():
                            raise ValueError(f'cannot decode {video} frame {index}')
                        cursor += 1
                    ok, pixels = capture.retrieve()
                    if not ok:
                        raise ValueError(f'cannot read {video} frame {index}')
                    when = absolute_time(video, second)
                    image = 'data:image/jpeg;base64,' + base64.b64encode(jpeg_bytes(pixels)).decode('ascii')
                    yield Frame(f'{video}-f{index}', (when - origin).total_seconds(), image, index, when.isoformat())
            finally:
                capture.release()

    session_type = replay.Session
    session_id = 'hubego-' + person

    def session(_legacy_id, foreground, workers, path, config, **kwargs):
        return session_type(session_id, foreground, workers, path.with_name(session_id), config, **kwargs)

    replay.absolute_time = absolute_time
    replay.iter_frames = iter_frames
    replay.Session = session
    replay.emit = lambda event, **values: emit(event, person=person, **values)
    return replay


async def verify_services(client):
    for port in PORTS:
        url = f'http://127.0.0.1:{port}'
        models = (await client.get(url + '/v1/models')).raise_for_status().json()
        if MODEL not in {row['id'] for row in models['data']}:
            raise RuntimeError(f'the pinned 27B model is unavailable on port {port}')
        metrics = (await client.get(url + '/metrics')).raise_for_status().text
        loads = re.findall(r'^vllm:num_requests_(?:running|waiting)\{[^\n]*\}\s+(\S+)$', metrics, re.M)
        if any(map(float, loads)):
            raise RuntimeError(f'the existing 27B service on port {port} is currently busy')
    with the_proxy():
        pass


def the_proxy():
    return socket.create_connection(('127.0.0.1', 8990), timeout=5)


def rollup_day(root, person, day):
    import hd_epic_audit_rollup as audit

    run = root / person
    capture = read(run / f'{day}.capture.json')
    if capture['status'] != 'completed' or capture['frames'] != capture['expected_frames']:
        raise ValueError('only a complete daily database may be consolidated')
    with the_proxy():
        pass
    os.environ.update({key: audit.PROXY for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy')})
    os.environ.update(NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
    audit.consolidation.PROMPT += ('\n\nThis HubEgo replay uses source calendar dates and coarse dayparts. Exact clock times '
                                  'and ordering between different source recordings within a daypart were assigned for replay. '
                                  'Do not infer specific clock-time preferences or cross-recording ordering from those assigned times. '
                                  'Keep the indexed timestamps in evidence references as given.')
    target = run / 'profile-audit'
    shadow = target / 'rollup'
    target.mkdir(exist_ok=True)
    settings = read(run / 'config.json')
    settings['profile_memory']['directory'] = str(shadow / 'profiles')
    with (target / 'audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit.consolidate_day(target, shadow, day, settings, capture)


async def run_capture(root):
    plan = read(root / 'hubego-plan.json')
    cv2.setNumThreads(2)
    validate_sources(root, plan)
    base_settings = read(BASELINE / 'config.json')
    finished = {(person, day): asyncio.Event() for person in PEOPLE for day in DAYS}
    captures = {person: {} for person in PEOPLE}
    errors = {}
    embedding_calls = Counter()
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(60, connect=8)) as client:
        await verify_services(client)
        bridge, host = await embedding_bridge(client, embedding_calls)
        try:
            response = await client.post(host + '/embeddings', json={'model': EMBEDDING, 'messages': [[
                {'role':'system','content':[{'type':'text','text':"Represent the user's input."}]},
                {'role':'user','content':[{'type':'text','text':'HubEgo memory index health check.'}]},
            ]]})
            dims = len(response.raise_for_status().json()['data'][0]['embedding'])
            if dims != 4096:
                raise ValueError('unexpected embedding size')

            for person in PEOPLE:
                directory = root / person
                directory.mkdir(exist_ok=True)
                settings = json.loads(json.dumps(base_settings))
                settings['embedding'] = {'base_url': host, 'model': EMBEDDING}
                settings['profile_memory'] = {'directory': str(directory / 'profiles'), 'profile_id': 'hubego-' + person}
                write_json(directory / 'config.json', settings)
                write_json(directory / 'source-plan.json', plan['people'][person])
            emit('ready', model=MODEL, batch=base_settings['runtime']['input_buffer_frames'],
                 window=base_settings['runtime']['context_frame_budget'], sampling_fps=1, embedding_dim=dims)

            async def capture_queue(port, queue):
                for person, day in queue:
                    try:
                        group = plan['people'][person][day]
                        replay = replay_module(root, person, day, port, group)
                        run = root / person
                        captures[person][day] = await replay.record_day(run, day, group, read(run / 'config.json'))
                    except Exception as error:
                        errors[f'{person}/{day}/capture'] = f'{type(error).__name__}: {error}'
                        emit('capture_error', person=person, day=day, error=errors[f'{person}/{day}/capture'])
                    finally:
                        finished[person, day].set()

            async def consolidate_person(person):
                outputs = []
                run = root / person
                for day in DAYS:
                    await finished[person, day].wait()
                    if day not in captures[person]:
                        return
                    if not (run / 'profile-audit' / day / 'result.json').is_file():
                        emit('profile_pending', person=person, day=day)
                        child = await asyncio.create_subprocess_exec(sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                                                                      str(root), 'rollup', person, day)
                        status = await child.wait()
                        if status:
                            errors[f'{person}/{day}/codex'] = f'Codex rollup exited with status {status}'
                            emit('profile_error', person=person, day=day, status=status)
                            return
                    outputs.append(read(run / 'profile-audit' / day / 'result.json'))
                result = {'days': outputs, 'capture': {'days': captures[person]}, 'profile': outputs[-1]['profile'], 'clock': plan['clock']}
                write_json(run / 'profile-audit' / 'summary.json', result)
                emit('person_complete', person=person, profile=result['profile'])

            await asyncio.gather(*(capture_queue(port, queue) for port, queue in PORTS.items()),
                                 *(consolidate_person(person) for person in PEOPLE))
        finally:
            await bridge.cleanup()
    completed = {person: (root / person / 'profile-audit' / 'summary.json').is_file() for person in PEOPLE}
    result = {'completed': completed, 'errors': errors, 'embedding_calls': dict(embedding_calls)}
    write_json(root / 'run-report.json', result)
    emit('run_complete', **result)
    return bool(errors) or not all(completed.values())


if __name__ == '__main__':
    base = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2:
        if sys.argv[2] != 'rollup' or sys.argv[3] not in PEOPLE or sys.argv[4] not in DAYS:
            raise ValueError('invalid person-day rollup')
        rollup_day(base, sys.argv[3], sys.argv[4])
    else:
        with (base / 'replay.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(asyncio.run(run_capture(base)))

"""Causal EgoLifeQA replay from original clips, without supplied captions or gold evidence.

EgoLife filename/annotation times are HHMMSSFF at 20 fps. Integer ticks retain
gaps in recording and avoid a future frame at fractional query times. Dataset
clock labels stay in provenance; model video time is seconds since recording began.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import base64
import shutil
import time

from .agent_context import AgentConfig
from .checkpoints import prepare_save
from .estp import SequentialVideo
from .foreground import ForegroundClient
from .runtime import HarnessError, Session
from .settings import profile_store, resolve_settings
from .types import Frame
from .wearable import TASK_INSTRUCTIONS, dump, settle
from .workers import Workers

SOURCE_FPS = 20
POLICY = 'egolife_recorded_prefix_fixed_1fps'


def clock_ticks(day, clock):
    match = re.fullmatch(r'DAY([1-7])', str(day))
    value = str(clock).zfill(8)
    if not match or not re.fullmatch(r'\d{8}', value):
        raise ValueError('Expected DAY1-DAY7 and HHMMSSFF')
    hour, minute, second, frame = (int(value[i:i + 2]) for i in (0, 2, 4, 6))
    if hour >= 24 or minute >= 60 or second >= 60 or frame >= SOURCE_FPS:
        raise ValueError('Invalid 20-fps EgoLife clock label')
    return (((int(match[1]) - 1) * 86400 + hour * 3600 + minute * 60 + second) * SOURCE_FPS + frame)


def public_question(row):
    """Only the question/options enter inference; target/trigger/reason/answer do not."""
    question = row['question'].strip()
    options = {letter: row['choice_' + letter.lower()].strip() for letter in 'ABCD'}
    if not question or not all(options.values()):
        raise ValueError('Missing EgoLifeQA question/options')
    return {'id': str(row['ID']), 'query_time': dict(row['query_time']),
            'question': question, 'options': options}


def question_clock_ticks(day, clock):
    """Match official EgoRAG time_to_frame_idx, including overflowing FF labels.

    Source filenames remain strictly validated by clock_ticks. Some QA labels
    use FF=20..56; official code adds the frame count arithmetically, so these
    carry into later seconds rather than disappearing from evaluation.
    """
    value = str(clock).zfill(8)
    if not re.fullmatch(r'\d{8}', value):
        raise ValueError('Expected HHMMSSFF')
    return clock_ticks(day, value[:6] + '00') + int(value[6:])


def question_text(question):
    return question['question'] + '\n' + '\n'.join(f'{key}. {question["options"][key]}' for key in 'ABCD')


def scan_clips(data_directory, manifest, *, participant, through_tick):
    """Read original video metadata only, never annotation evidence/captions."""
    import cv2

    root = Path(data_directory).resolve()
    result = []
    for item in manifest['files']:
        relative = Path(item['path'])
        if relative.parts[0] != participant or relative.suffix != '.mp4':
            continue
        day = relative.parts[1]
        start = clock_ticks(day, relative.stem.rsplit('_', 1)[-1])
        if start > through_tick:
            continue
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != item['bytes']:
            raise FileNotFoundError(f'Missing or incomplete required prefix clip: {relative}')
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f'Cannot open source clip: {relative}')
            fps = cap.get(cv2.CAP_PROP_FPS)
            nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if abs(fps - SOURCE_FPS) > 1e-6 or nframes < 1 or min(width, height) < 1:
            raise ValueError(f'Unexpected source frame rate/shape: {relative}')
        result.append({'path': str(path), 'relative_path': str(relative), 'day': day,
                       'start_tick': start, 'end_tick': start + nframes, 'nframes': nframes,
                       'fps': fps, 'width': width, 'height': height,
                       'bytes': item['bytes'], 'sha256': item['sha256']})
    result.sort(key=lambda c: (c['start_tick'], c['relative_path']))
    if not result or result[0]['start_tick'] > through_tick:
        raise ValueError('No recorded history before the question')
    if len({c['start_tick'] for c in result}) != len(result):
        raise ValueError('Ambiguous duplicate source clip starts')
    return result


def make_plan(clips, query_tick, *, batch=8):
    """One fixed grid across clips; skip unrecorded gaps and flush before questions."""
    if type(batch) is not int or batch < 1 or not clips:
        raise ValueError('Need clips and a positive input batch')
    origin = clips[0]['start_tick']
    if query_tick < origin:
        raise ValueError('Question precedes the first recording')
    observations, pending, gaps = [], [], []
    total_frames, last_tick, covered_end, recorded_ticks = 0, None, origin, 0

    def flush():
        if pending:
            observations.append({'video_time': pending[-1]['video_time'], 'frames': pending.copy(), 'question': False})
            pending.clear()

    for index, clip in enumerate(clips):
        start = clip['start_tick']
        if start > query_tick:
            break
        end = min(clip['end_tick'], clips[index + 1]['start_tick'] if index + 1 < len(clips) else clip['end_tick'])
        if end <= start:
            raise ValueError('Overlapping or invalid source timeline')
        if start > covered_end:
            flush()
            gaps.append([(covered_end - origin) / SOURCE_FPS, (start - origin) / SOURCE_FPS])
        recorded_ticks += max(0, min(end, query_tick) - start)
        covered_end = max(covered_end, end)
        first_sample = max(0, (start - origin + SOURCE_FPS - 1) // SOURCE_FPS)
        tick = origin + first_sample * SOURCE_FPS
        while tick < end and tick <= query_tick:
            local_index = tick - start
            if not 0 <= local_index < clip['nframes'] or last_tick is not None and tick <= last_tick:
                raise ValueError('Noncausal or duplicate sampled frame')
            pending.append({'id': f'f{tick - origin}', 'video_time': (tick - origin) / SOURCE_FPS,
                            'clip_index': index, 'source_frame_index': local_index,
                            'source_clock_tick': tick})
            total_frames += 1
            last_tick = tick
            tick += SOURCE_FPS
            if len(pending) == batch:
                flush()
    flush()
    if not total_frames:
        raise ValueError('No available sampled frames')
    if covered_end <= query_tick:
        gaps.append([(covered_end - origin) / SOURCE_FPS, (query_tick - origin) / SOURCE_FPS])
    query_seconds = (query_tick - origin) / SOURCE_FPS
    # A fractional question is a user-only round, after flushing all prior frames.
    if observations[-1]['video_time'] == query_seconds:
        observations[-1]['question'] = True
    else:
        observations.append({'video_time': query_seconds, 'frames': [], 'question': True})
    return {
        'policy': POLICY, 'origin_tick': origin, 'query_tick': query_tick,
        'query_video_time': query_seconds, 'elapsed_span_seconds': query_seconds,
        'recorded_video_seconds': recorded_ticks / SOURCE_FPS,
        'frame_count': total_frames, 'observation_count': len(observations),
        'gaps_seconds': gaps, 'batch': batch, 'sample_fps': 1,
        'max_pixels': 262144, 'jpeg_quality': 90, 'observations': observations,
    }


class TimelineSource:
    def __init__(self, clips, *, verify_hash=True):
        self.clips, self.verify_hash = clips, verify_hash
        self.source, self.clip_index = None, None
        self.verified = set()

    def load(self, steps):
        result = []
        for step in steps:
            index = step['clip_index']
            clip = self.clips[index]
            if index != self.clip_index:
                self.close()
                if self.verify_hash:
                    digest = hashlib.sha256()
                    with Path(clip['path']).open('rb') as handle:
                        for chunk in iter(lambda: handle.read(4 * 1024**2), b''):
                            digest.update(chunk)
                    if digest.hexdigest() != clip['sha256']:
                        raise ValueError('Source video digest mismatch: ' + clip['relative_path'])
                    self.verified.add(index)
                self.source, self.clip_index = SequentialVideo(clip['path']), index
                if self.source.nframes != clip['nframes'] or self.source.fps != SOURCE_FPS:
                    raise ValueError('Source video metadata changed after planning')
            local_index = step['source_frame_index']
            local = self.source.load([{'index': local_index, 'source_time': local_index / SOURCE_FPS}])[0]
            result.append(Frame(step['id'], step['video_time'], local.image, local_index))
        return result

    def close(self):
        if self.source is not None:
            self.source.close()
        self.source, self.clip_index = None, None


class CachedTimelineSource:
    """Reuse verified original JPEG samples, never their old semantic memory."""
    def __init__(self, clips, database):
        self.original = TimelineSource(clips)
        self.verified = self.original.verified
        self.clips = clips
        self.db = sqlite3.connect('file:' + str(Path(database).resolve()) + '?mode=ro', uri=True)
        self.db.row_factory = sqlite3.Row

    def load(self, steps):
        result = []
        for step in steps:
            row = self.db.execute('SELECT ts,path,mime,sha256 FROM frames WHERE session=? AND id=?',
                                  ('sample', step['id'])).fetchone()
            if row is None:
                result.extend(self.original.load([step]))
                continue
            if row['ts'] != step['video_time']:
                raise ValueError('Cached source frame timestamp conflict')
            index = step['clip_index']
            if index not in self.verified:
                clip = self.clips[index]
                with Path(clip['path']).open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != clip['sha256']:
                        raise ValueError('Original video changed since the cache was created')
                self.verified.add(index)
            raw = Path(row['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise ValueError('Cached source JPEG checksum mismatch')
            image = 'data:' + row['mime'] + ';base64,' + base64.b64encode(raw).decode()
            result.append(Frame(step['id'], step['video_time'], image, step['source_frame_index']))
        return result

    def close(self):
        self.original.close()
        self.db.close()


async def run_case(question, clips, plan, settings, directory, *, timeout=7 * 86400,
                   stop_file=None, minimum_free_bytes=16 * 2**30, resume_from=None,
                   checkpoint_interval=8, pause_file=None):
    """Fresh independent Session per question; the complete recorded prefix is consumed."""
    directory = Path(directory)
    if (directory / 'report.json').exists():
        raise FileExistsError('Use a fresh EgoLifeQA attempt directory')
    directory.mkdir(parents=True, exist_ok=True)
    if plan['query_tick'] != clock_ticks(question['query_time']['date'], question['query_time']['time']):
        raise ValueError('Question cutoff differs from the source plan')
    settings = resolve_settings(settings, benchmark='egolongqa')
    settings['background'], settings['transcription'] = None, None
    settings['foreground']['task_instructions'] = TASK_INSTRUCTIONS['egolongqa']
    settings['profile_memory'] = {'directory': str(directory / 'profile'), 'profile_id': 'sample'}
    config = AgentConfig(**settings.get('runtime', {}))
    if config.profile_memory_enabled or config.real_time_enabled and config.real_time_source != 'simulated':
        raise ValueError('This visual diagnostic disables profile memory and actual recording-time injection; a simulated benchmark clock is supported')
    if config.memory_update_interval_rounds != 1 or config.input_buffer_frames != plan['batch']:
        raise ValueError('EgoLifeQA must use the selected batch and per-input memory review')
    start = time.monotonic()
    report = {
        'benchmark': 'EgoLifeQA', 'id': question['id'], 'status': 'running',
        'started_at': datetime.now(timezone.utc).isoformat(),
        'model': settings['foreground']['model'], 'input_policy': POLICY,
        'sample_fps': 1, 'input_buffer_frames': config.input_buffer_frames,
        'context_frame_budget': config.context_frame_budget, 'memory_update_interval_rounds': 1,
        'audio': 'disabled; selected question has need_audio=false', 'profile_memory': False,
        'source_caption_or_transcript_input': False, 'source_clock_injected': False,
        'capture_clock': {'source': config.real_time_source, 'origin': config.real_time_origin,
                          'injected': config.real_time_injection},
        'expected_observations': len(plan['observations']), 'expected_frames': plan['frame_count'],
        'query_video_time': plan['query_video_time'], 'elapsed_span_seconds': plan['elapsed_span_seconds'],
        'recorded_video_seconds': plan['recorded_video_seconds'], 'gaps_seconds': plan['gaps_seconds'],
        'observations_done': 0, 'frames_seen': 0, 'inference_seconds': 0.0,
    }
    prediction = {'id': question['id'], 'mcq_answer': ''}
    source = TimelineSource(clips)
    foreground = ForegroundClient(settings['foreground'])
    workers = Workers(settings, directory / 'evidence')
    profile = profile_store(settings, directory / 'profile')
    session = Session('sample', foreground, workers, directory / 'trace', config, profiles=profile)
    if type(checkpoint_interval) is not int or checkpoint_interval < 1:
        raise ValueError('checkpoint_interval must be a positive integer')
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    question_hash = hashlib.sha256(json.dumps(question, sort_keys=True).encode()).hexdigest()
    next_index = 0
    previous_wall_seconds = 0
    if resume_from:
        saved = session.restore_checkpoint(resume_from)
        if saved['id'] != question['id'] or saved['plan_sha256'] != plan_hash or saved['question_sha256'] != question_hash:
            raise ValueError('Checkpoint belongs to another question/video plan')
        next_index = saved['next_observation']
        if not 0 <= next_index <= len(plan['observations']):
            raise ValueError('Invalid checkpoint video cursor')
        report.update(saved['report'])
        previous_wall_seconds = report.get('wall_seconds', 0)
        for key in ('error', 'error_code', 'finished_at'):
            report.pop(key, None)
        report.update(status='running', resumed_at=datetime.now(timezone.utc).isoformat(),
            resume_from=str(Path(resume_from).resolve()), resumed_observations=next_index,
            resumed_frames=report['frames_seen'], segment_started_at=datetime.now(timezone.utc).isoformat())
        prediction = saved['prediction']
        source.verified.update(saved.get('verified_clips', []))
    async def persist(index, *, required=False):
        waiting = time.monotonic()
        try:
            remaining = None if timeout is None else max(0, timeout - report['inference_seconds'])
            if not await prepare_save(session, wait=required, timeout=remaining):
                return None
        finally:
            if required:
                report['inference_seconds'] += time.monotonic() - waiting
        value = {'benchmark': 'EgoLifeQA', 'id': question['id'], 'next_observation': index,
            'plan_sha256': plan_hash, 'question_sha256': question_hash,
            'report': report, 'prediction': prediction, 'verified_clips': sorted(source.verified)}
        return await session.save_checkpoint(directory / 'checkpoints/latest.json', progress=value)
    dump(directory / 'execution_settings.json', {
        'runtime': asdict(config), 'foreground': {k: settings['foreground'].get(k) for k in
            ('base_url', 'model', 'image_transport', 'max_tokens', 'compaction_max_tokens', 'task_instructions')},
        'embedding_model': (settings.get('embedding') or {}).get('model'),
        'foreground_temperature': settings['foreground'].get('temperature', 1.0),
        'resume_from': str(resume_from) if resume_from else None,
        'checkpoint_interval_observations': checkpoint_interval,
        'source_files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
    })
    dump(directory / 'prediction.json', prediction)
    dump(directory / 'progress.json', report)
    journal_path = directory / 'observations.jsonl'
    try:
        with journal_path.open('a') as journal:
            for index, observation in enumerate(plan['observations']):
                if index < next_index:
                    continue
                skips_before = len(session.skipped_turns)
                if pause_file and Path(pause_file).exists():
                    report['status'] = 'paused'
                    await persist(index, required=True)
                    break
                if stop_file and Path(stop_file).exists():
                    raise HarnessError('stopped_by_user', 'Local EgoLifeQA stop requested')
                while shutil.disk_usage(directory).free < minimum_free_bytes:
                    report['admission_paused'] = 'low_disk_space'
                    dump(directory / 'progress.json', report)
                    if stop_file and Path(stop_file).exists():
                        raise HarnessError('stopped_by_user', 'Local EgoLifeQA stop requested')
                    await asyncio.sleep(10)
                report.pop('admission_paused', None)
                frames = source.load(observation['frames'])
                if any(frame.video_time > observation['video_time'] or frame.video_time > plan['query_video_time'] for frame in frames):
                    raise ValueError('Future video frame entered a causal observation')
                remaining = None if timeout is None else timeout - report['inference_seconds']
                if remaining is not None and remaining <= 0:
                    raise TimeoutError('EgoLifeQA total inference budget exhausted')
                call_start = time.monotonic()
                try:
                    async with asyncio.timeout(remaining):
                        await session.submit(frames=frames,
                            text=question_text(question) if observation['question'] else None,
                            video_time=observation['video_time'], request_id=f'batch-{index}',
                            end_of_stream=index + 1 == len(plan['observations']))
                        utterances = await settle(session, None if remaining is None else remaining - (time.monotonic() - call_start),terminal_only=True)
                finally:
                    report['inference_seconds'] += time.monotonic() - call_start
                skipped = session.skipped_turns[skips_before:]
                if observation['question']:
                    answer = '\n'.join(utterances).strip()
                    if answer and (len(answer) != 1 or answer not in 'ABCD'):
                        raise HarnessError('invalid_answer_format', 'EgoLifeQA requires exactly one option letter; no guessed extraction')
                    prediction['mcq_answer'] = answer
                elif utterances:
                    raise HarnessError('premature_answer', 'EgoLifeQA must observe silently before the question')
                journal.write(json.dumps({'index': index, 'video_time': observation['video_time'],
                    'frame_ids': [f.id for f in frames], 'source_frames': observation['frames'],
                    'question': observation['question'], 'utterances': utterances,
                    'skipped_turn_ids': [row['turn_id'] for row in skipped],
                    'foreground_turns': session.turn_count, 'elapsed_seconds': time.monotonic() - call_start}, ensure_ascii=False) + '\n')
                journal.flush()
                report.update(observations_done=index + 1, frames_seen=report['frames_seen'] + len(frames),
                    last_video_time=observation['video_time'], foreground_turns=session.turn_count,
                    updated_at=datetime.now(timezone.utc).isoformat(), wall_seconds=previous_wall_seconds + time.monotonic() - start)
                report['model_calls'] = dict(session.model_calls)
                report.update(session.skip_report())
                pausing = bool(pause_file and Path(pause_file).exists())
                if pausing:
                    report['status'] = 'paused'
                if (index + 1 != len(plan['observations']) or pausing) and (
                        index == next_index or (index + 1) % checkpoint_interval == 0 or skipped or pausing):
                    journal.flush()
                    os.fsync(journal.fileno())
                    checkpoint = await persist(index + 1,
                        required=pausing or index + 1 == len(plan['observations']))
                    if checkpoint:
                        report['latest_checkpoint'] = checkpoint['path']
                        report['checkpoint_observations'] = index + 1
                dump(directory / 'prediction.json', prediction)
                dump(directory / 'progress.json', report)
                if pausing:
                    break
        if report['status'] != 'paused':
            async def tail_round(remaining):
                await settle(session, remaining, terminal_only=True)
                from .answer_selection import first_submission
                submitted = first_submission(session)
                if submitted:
                    answer = submitted['text'].strip()
                    if answer and (len(answer) != 1 or answer not in 'ABCD'):
                        raise HarnessError('invalid_answer_format', 'EgoLifeQA requires exactly one option letter; no guessed extraction')
                    prediction['mcq_answer'] = answer
                    dump(directory / 'prediction.json', prediction)
            tail_started = time.monotonic()
            report['tool_tail'] = {'status':'running'}
            try:
                report['tool_tail'] = await session.finish_stream(
                    timeout=None if timeout is None else max(0, timeout-report['inference_seconds']),
                    on_round=tail_round)
            except Exception as exc:
                report['tool_tail'] = {'status':'failed', 'error':f'{type(exc).__name__}: {exc}'}
                raise
            finally:
                report['inference_seconds'] += time.monotonic() - tail_started
            report['status'] = 'completed'
            report.update(foreground_turns=session.turn_count, model_calls=dict(session.model_calls), **session.skip_report())
            checkpoint = await persist(len(plan['observations']), required=True)
            report['latest_checkpoint'] = checkpoint['path']
            report['checkpoint_observations'] = len(plan['observations'])
    except Exception as exc:
        report.update(status='failed', error=type(exc).__name__ + ': ' + str(exc),
                      error_code=getattr(exc, 'code', 'evaluation_error'))
    finally:
        source.close()
        report.update(session.skip_report())
        report['verified_source_clips'] = len(source.verified)
        report['model_calls'] = session.model_calls
        report['tool_errors'] = [{k: j.get(k) for k in ('id', 'kind', 'error', 'error_details')}
                                 for j in session.jobs.values() if j['status'] == 'failed']
        await session.close()
        profile.close()
        await foreground.close()
        await workers.close()
        report.update(wall_seconds=previous_wall_seconds + time.monotonic() - start,
                      segment_wall_seconds=time.monotonic() - start, finished_at=datetime.now(timezone.utc).isoformat())
        dump(directory / 'prediction.json', prediction)
        dump(directory / 'report.json', report)
    return prediction, report

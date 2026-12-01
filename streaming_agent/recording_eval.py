"""One causal Session and memory store per recording, with timed user questions."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from .agent_context import AgentConfig
from .foreground import ForegroundClient
from .runtime import Session
from .settings import profile_store, resolve_settings
from .wearable import dump, load_frames, settle, TASK_INSTRUCTIONS
from .workers import Workers
from . import checkpoints

DRIVER = 'recording_timeline_v1'
MCQ_INSTRUCTIONS = (
    'Observe one continuous first-person recording; stay silent between arriving questions. '
    'Register each as a separate mode=choice task with a new task_id; preserve the full '
    'question/requirements and ALL labeled options, including labels beyond D (up to J). '
    'Use current context and earlier evidence as needed. Call at most one tool in a response; '
    'tool results become available on the next external observation as the video continues. '
    'Submit one option label in speech.text and that task_id in speech.focus, '
    'with terminate(task_id) in the SAME response; '
    'the first submission is final. Then continue observing; never anticipate later questions '
    'or reuse another question task.'
)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def recording_contract(recording):
    source = {k: v for k, v in recording['source'].items() if k != 'clips'}
    return fingerprint({'id': recording['id'], 'benchmark': recording['benchmark'],
                        'questions': recording['questions'], 'source': source, 'seed': recording.get('seed')})


def consumed_plan(recording, observations, index):
    clips = recording['source'].get('clips', [])
    last_clip = max((f['clip_index'] for o in observations[:index] for f in o['frames']
                     if 'clip_index' in f), default=-1)
    return {'consumed_observations_sha256': fingerprint(observations[:index]),
            'consumed_source_clips': last_clip + 1,
            'consumed_source_sha256': fingerprint(clips[:last_clip + 1])}


def validate_extension(recording, observations, saved):
    if not recording.get('allow_plan_extension') or saved.get('recording_contract_sha256') != recording_contract(recording):
        raise ValueError('Recording/questions changed since the checkpoint')
    index = saved['next_observation']
    if index > len(observations) or fingerprint(observations[:index]) != saved.get('consumed_observations_sha256'):
        raise ValueError('Plan extension changes an already consumed input')
    clips = recording['source'].get('clips', [])
    count = saved.get('consumed_source_clips', 0)
    if count > len(clips) or fingerprint(clips[:count]) != saved.get('consumed_source_sha256'):
        raise ValueError('Plan extension changes an already consumed source video')


def timed_questions(base, questions, *, frame_time='video_time'):
    """Split at question times; retain original camera boundaries and sample each frame once."""
    if len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Duplicate question IDs within a recording')
    ordered = sorted(enumerate(questions), key=lambda pair: (pair[1]['video_time'], pair[0]))
    if any(not q['text'].strip() or q['video_time'] < 0 for _, q in ordered):
        raise ValueError('Invalid question text/time')
    output, pending, cursor = [], [], 0

    def question():
        nonlocal cursor
        q = ordered[cursor][1]
        if any(f[frame_time] > q['video_time'] for f in pending):
            raise ValueError('Future frame entered a question batch')
        output.append({'video_time': q['video_time'], 'frames': list(pending),
                       'question_id': q['id'], 'text': q['text']})
        pending.clear()
        cursor += 1

    def flush():
        if pending:
            output.append({'video_time': pending[-1][frame_time], 'frames': list(pending),
                           'question_id': None, 'text': None})
            pending.clear()

    previous = -1
    for observation in base:
        for frame in observation['frames']:
            at = frame[frame_time]
            if at <= previous:
                raise ValueError('Duplicate or reordered source frames')
            while cursor < len(ordered) and ordered[cursor][1]['video_time'] < at:
                question()
            pending.append(frame)
            previous = at
        while cursor < len(ordered) and ordered[cursor][1]['video_time'] <= observation['video_time']:
            question()
        flush()
    while cursor < len(ordered):
        question()
    assert sum(len(o['frames']) for o in output) == sum(len(o['frames']) for o in base)
    return output


class PreparedSource:
    def __init__(self, root):
        self.root = Path(root)
        self.verified = set()

    def load(self, frames):
        return load_frames(self.root, frames)

    def close(self):
        pass


def source_for(recording):
    if recording['source']['kind'] == 'egolife':
        from .egolife import TimelineSource, CachedTimelineSource
        if recording['source'].get('cache_database'):
            return CachedTimelineSource(recording['source']['clips'], recording['source']['cache_database'])
        return TimelineSource(recording['source']['clips'])
    if recording['source']['kind'] == 'prepared':
        return PreparedSource(recording['source']['root'])
    raise ValueError('Unknown recording source')


def audio_source_for(recording, source, config):
    if not config:
        return None
    if recording['source']['kind'] != 'egolife':
        raise ValueError('Recording audio requires original EgoLife clips')
    from .egolife_audio import TimelineAudioSource
    chunk_seconds = float(config.get('chunk_seconds', 8))
    if chunk_seconds > float(config.get('segment_seconds', 16)):
        raise ValueError('Audio chunks cannot exceed the ASR segment window')
    return TimelineAudioSource(recording['source']['clips'], recording['source']['origin_tick'],
        chunk_seconds=chunk_seconds, verified=source.verified)


async def transcribe_observation(session, reader, cutoff):
    """In blocking replay, admit frames and their finished ASR in one model turn."""
    stream = session.transcription
    callback = stream.on_update
    # Earlier observations are settled. Completion notices stay in the trace but
    # must not launch inference on the previous frame batch during preprocessing.
    stream.on_update = lambda: None
    try:
        before = len(reader.errors)
        chunks = await asyncio.to_thread(reader.until, cutoff)
        for chunk in chunks:
            session.preprocess_audio(chunk, cutoff)
            await stream.wait_until(chunk.end_time)
        for error in reader.errors[before:]:
            stream.source_unavailable(**error)
        await stream.wait_until(cutoff)
    finally:
        stream.on_update = callback


def seed_tail(recording, session, saved):
    """Import a passive legacy prefix without changing its history or replaying its frames."""
    seed = recording['seed']
    if saved.get('plan_sha256') != seed['legacy_plan_sha256']:
        raise ValueError('Legacy checkpoint differs from the selected seed plan')
    count = saved['report']['frames_seen']
    flat = [f for o in recording['observations'] for f in o['frames']]
    prefix = flat[:count]
    if len(prefix) != count or fingerprint(prefix) != seed['source_prefix_sha256']:
        raise ValueError('The restored frames are not this recording prefix')
    if set(session.frame_hashes) != {f['id'] for f in prefix}:
        raise ValueError('Restored frame identities differ from the source prefix')
    if session.inputs or session.instructions:
        raise ValueError('Legacy migration requires a passive pre-question checkpoint')
    if any(q['video_time'] <= session.video_time for q in recording['questions']):
        raise ValueError('Cannot insert an unanswered past question after seeing future video')
    seen = set(session.frame_hashes)
    result = []
    for item in recording['observations']:
        frames = [f for f in item['frames'] if f['id'] not in seen]
        if frames or item['question_id'] is not None:
            if item['video_time'] < session.video_time:
                raise ValueError('Continuation precedes the checkpoint')
            result.append({**item, 'frames': frames})
    return result, count


def collect_deliveries(session, before, input_to_question, predictions):
    """Associate actual delivered receipts using provenance owned by the harness."""
    unmatched = []
    from .answer_selection import ordered_receipts
    for receipt in ordered_receipts(session):
        if receipt in before:
            continue
        job = session.jobs[receipt]
        sources = job.get('source_input_ids', [])
        eligible = [uid for uid in sources if uid in input_to_question]
        if not eligible:
            unmatched.append({'receipt_id': receipt, 'text': job['result']['text'], 'source_input_ids': sources})
            continue
        # Conversation clarifications may retain the original task's source too.
        uid = max(eligible, key=lambda x: (session.inputs[x]['video_time'], int(x[1:])))
        qid = input_to_question[uid]
        row = predictions[qid]
        from .answer_selection import terminal_tasks
        terminal=bool(terminal_tasks(job))
        row['deliveries'].append({'receipt_id': receipt, 'text': job['result']['text'],
                                  'source_input_ids': sources, 'video_time': job['video_time'],
                                  'terminal':terminal,'counted':terminal and not row.get('answer_locked',False)})
        if row.get('answer_locked') or not terminal:continue
        row['answer']=job['result']['text'].strip()
        row['answer_locked']=True
        row['final_receipt_id']=receipt
        valid = bool(row['answer']) and (row['answer_format'] != 'mcq' or
            row['answer'] in row.get('option_labels', ('A', 'B', 'C', 'D')))
        row['status'] = 'answered' if valid else 'invalid_answer_format'
    # Silent termination submits an empty answer, not earlier progress speech.
    for task in session.instructions.values():
        if task['status']!='completed' or task.get('mode') not in {'question','choice'}:continue
        for uid in task.get('source_input_ids',[]):
            qid=input_to_question.get(uid)
            if qid is not None and not predictions[qid].get('answer_locked'):
                predictions[qid].update(answer='',answer_locked=True,status='unanswered')
    return unmatched


async def run_recording(recording, settings, directory, *, resume_from=None,
                        timeout=7 * 86400, checkpoint_interval=8, pause_file=None,
                        stop_file=None, minimum_free_bytes=16 * 2**30):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('Use a fresh recording attempt; existing traces are preserved')
    directory.mkdir(parents=True)
    settings = resolve_settings(settings, benchmark='egolongqa' if recording['benchmark'].lower() == 'egolifeqa' else 'egoconv')
    settings['background'] = None
    mcq = all(q['answer_format'] == 'mcq' for q in recording['questions'])
    settings['foreground']['task_instructions'] = MCQ_INSTRUCTIONS if mcq else TASK_INSTRUCTIONS['egoconv']
    settings['profile_memory'] = {'directory': str(directory / 'profile'), 'profile_id': 'sample'}
    config = AgentConfig(**settings.get('runtime', {}))
    if config.profile_memory_enabled or config.real_time_enabled and config.real_time_source != 'simulated':
        raise ValueError('These replays disable profile memory and actual recording-time injection; a simulated benchmark clock is supported')
    if type(checkpoint_interval) is not int or checkpoint_interval < 1:
        raise ValueError('checkpoint_interval must be a positive integer')
    started = time.monotonic()
    foreground = ForegroundClient(settings['foreground'])
    workers = Workers(settings, directory / 'evidence')
    profile = profile_store(settings, directory / 'profile')
    session = Session('sample', foreground, workers, directory / 'trace', config, profiles=profile)
    source = source_for(recording)
    audio_source = audio_source_for(recording, source, settings.get('transcription'))
    digest = fingerprint(recording)
    observations, prior_frames, next_index, previous_wall = recording['observations'], 0, 0, 0
    predictions = {q['id']: {'id': q['id'], 'query_video_time': q['video_time'],
        'answer_format': q['answer_format'], 'status': 'pending', 'answer': '', 'deliveries': []} for q in recording['questions']}
    for q in recording['questions']:
        if q.get('options'):
            predictions[q['id']]['option_labels'] = list(q['options'])
    input_to_question = {}
    report = {'benchmark': recording['benchmark'], 'recording_id': recording['id'], 'driver': DRIVER,
        'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
        'model': settings['foreground']['model'], 'foreground_temperature': settings['foreground'].get('temperature', 1),
        'capture_clock': {'source': config.real_time_source, 'origin': config.real_time_origin,
                          'injected': config.real_time_injection},
        'sample_fps': 1, 'input_buffer_frames': config.input_buffer_frames,
        'context_frame_budget': config.context_frame_budget, 'memory_update_interval_rounds': config.memory_update_interval_rounds,
        'audio_enabled': audio_source is not None,
        'asr_model': settings['transcription']['model'] if audio_source else None,
        'questions_total': len(predictions), 'questions_presented': 0, 'questions_answered': 0,
        'observations_done': 0, 'frames_seen': 0, 'new_frames_seen': 0, 'inference_seconds': 0.0,
        'expected_frames': sum(len(o['frames']) for o in observations), 'unmatched_deliveries': []}
    from .answer_selection import POLICY
    report['answer_policy']=POLICY

    async def persist(index, *, required=False):
        waiting = time.monotonic()
        try:
            remaining = None if timeout is None else max(0, timeout - report['inference_seconds'])
            if not await checkpoints.prepare_save(session, wait=required, timeout=remaining):
                return None
        finally:
            if required:
                report['inference_seconds'] += time.monotonic() - waiting
        report.update(model_calls=dict(session.model_calls), **session.skip_report())
        return await session.save_checkpoint(directory / 'checkpoints/latest.json', progress={
            'driver': DRIVER, 'recording_id': recording['id'], 'recording_sha256': digest,
            'recording_contract_sha256': recording_contract(recording),
            **consumed_plan(recording, observations, index),
            'next_observation': index, 'report': report, 'predictions': predictions,
            'input_to_question': input_to_question, 'verified_clips': sorted(source.verified),
            'audio_position': audio_source.position if audio_source else None})

    try:
        if resume_from:
            saved = session.restore_checkpoint(resume_from)
            session.trace.emit('recording_continuation', recording_id=recording['id'],
                checkpoint=str(resume_from), prompt_sha256=checkpoints.prompt_digest(session.prompt))
            if saved.get('driver') == DRIVER:
                if saved['recording_sha256'] != digest:
                    validate_extension(recording, observations, saved)
                    session.trace.emit('recording_plan_extended', previous_sha256=saved['recording_sha256'],
                                       recording_sha256=digest, consumed_observations=saved['next_observation'])
                report.update(saved['report'])
                predictions, input_to_question = saved['predictions'], saved['input_to_question']
                # Re-select past speech from durable receipts, with no inference
                # or frame replay. The previous attempt's predictions stay intact.
                for row in predictions.values():
                    if row['status']!='pending':row.update(answer='',deliveries=[],answer_locked=False,status='unanswered')
                collect_deliveries(session,set(),input_to_question,predictions)
                report['answer_policy_migrated_from_checkpoint']=True
                next_index = saved['next_observation']
                if recording.get('seed'):
                    observations, prior_frames = seed_tail_for_native(recording)
            else:
                observations, prior_frames = seed_tail(recording, session, saved)
                report.update(frames_seen=prior_frames, inherited_frames=prior_frames,
                    inference_seconds=saved['report'].get('inference_seconds', 0),
                    started_at=saved['report']['started_at'])
                previous_wall = saved['report'].get('wall_seconds', 0)
            source.verified.update(saved.get('verified_clips', []))
            if audio_source:
                if saved.get('audio_position') is None:
                    raise ValueError('Audio replay requires a checkpoint with its audio cursor')
                audio_source.seek(saved['audio_position'])
            previous_wall = report.get('wall_seconds', previous_wall)
            report.update(status='running', resumed_at=datetime.now(timezone.utc).isoformat(),
                resume_from=str(resume_from), resumed_frames=report['frames_seen'])
        report.update(expected_observations=len(observations), last_video_time=session.video_time,
            expected_frames=sum(len(o['frames']) for o in recording['observations']),
            plan_complete=recording.get('plan_complete', True),
            planned_question_count=sum(o['question_id'] is not None for o in observations))
        dump(directory / 'execution_settings.json', {'runtime': asdict(config), 'driver': DRIVER,
            'foreground_temperature': settings['foreground'].get('temperature', 1),
            'foreground': {k: settings['foreground'].get(k) for k in ('model', 'image_transport', 'task_instructions')},
            'transcription': settings.get('transcription'),
            'recording_sha256': digest, 'resume_from': str(resume_from) if resume_from else None})
        dump(directory / 'progress.json', report)
        with (directory / 'observations.jsonl').open('x') as journal:
            for index, observation in enumerate(observations):
                if index < next_index:
                    continue
                if pause_file and Path(pause_file).exists():
                    report['status'] = 'paused'
                    await persist(index, required=True)
                    break
                if stop_file and Path(stop_file).exists():
                    raise RuntimeError('Recording stop requested')
                while shutil.disk_usage(directory).free < minimum_free_bytes:
                    report['admission_paused'] = 'low_disk_space'
                    dump(directory / 'progress.json', report)
                    if pause_file and Path(pause_file).exists():
                        report['status'] = 'paused'
                        await persist(index, required=True)
                        break
                    if stop_file and Path(stop_file).exists():
                        raise RuntimeError('Recording stop requested')
                    await asyncio.sleep(10)
                if report['status'] == 'paused':
                    break
                report.pop('admission_paused', None)
                frames = source.load(observation['frames'])
                if any(f.video_time > observation['video_time'] for f in frames):
                    raise ValueError('A future frame entered this input')
                before_inputs, before_receipts = set(session.inputs), set(session.receipts)
                skips_before = len(session.skipped_turns)
                call_started = time.monotonic()
                remaining = None if timeout is None else timeout - report['inference_seconds']
                if remaining is not None and remaining <= 0:
                    raise TimeoutError('Recording inference budget exhausted')
                qid = observation['question_id']
                try:
                    async with asyncio.timeout(remaining):
                        if audio_source:
                            await transcribe_observation(session, audio_source, observation['video_time'])
                        await session.submit(frames=frames, text=observation['text'],
                            video_time=observation['video_time'], request_id=f'{recording["id"]}:batch-{index}',
                            end_of_stream=bool(recording.get('plan_complete', True) and index == len(observations) - 1))
                        if qid is not None:
                            new_inputs = set(session.inputs) - before_inputs
                            if len(new_inputs) != 1:
                                raise ValueError('Question does not have exactly one trusted user input')
                            uid = next(iter(new_inputs))
                            input_to_question[uid] = qid
                            predictions[qid].update(status='presented', input_id=uid)
                        await settle(session, None if remaining is None else remaining - (time.monotonic() - call_started))
                finally:
                    report['inference_seconds'] += time.monotonic() - call_started
                report['unmatched_deliveries'].extend(collect_deliveries(
                    session, before_receipts, input_to_question, predictions))
                if qid is not None and predictions[qid]['status'] == 'presented':
                    predictions[qid]['status'] = 'unanswered'
                report.update(observations_done=index + 1, frames_seen=report['frames_seen'] + len(frames),
                    new_frames_seen=report['new_frames_seen'] + len(frames), last_video_time=session.video_time,
                    questions_presented=sum(p['status'] != 'pending' for p in predictions.values()),
                    questions_answered=sum(p['status'] == 'answered' for p in predictions.values()),
                    model_calls=dict(session.model_calls), updated_at=datetime.now(timezone.utc).isoformat(),
                    wall_seconds=previous_wall + time.monotonic() - started, **session.skip_report())
                if audio_source:
                    report.update(audio_received_through=audio_source.position / audio_source.rate,
                        audio_chunks=len(session.transcription.identities),
                        audio_source_errors=sum('source_clip' in e for e in session.transcription.entries),
                        asr_failed_chunks=sum(e['status'] == 'failed' for e in session.transcription.entries))
                journal.write(json.dumps({'index': index, 'video_time': observation['video_time'],
                    'frame_ids': [f.id for f in frames], 'question_id': qid,
                    'input_ids': sorted(set(session.inputs) - before_inputs),
                    'delivered_receipts': sorted(set(session.receipts) - before_receipts),
                    'skipped_turns': [s['turn_id'] for s in session.skipped_turns[skips_before:]]}) + '\n')
                journal.flush()
                pausing = bool(pause_file and Path(pause_file).exists())
                if pausing:
                    report['status'] = 'paused'
                real_end = recording.get('plan_complete', True) and index == len(observations) - 1
                if (not real_end or pausing) and (index == next_index or (index + 1) % checkpoint_interval == 0 or qid is not None or pausing or index == len(observations) - 1):
                    os.fsync(journal.fileno())
                    checkpoint = await persist(index + 1,
                        required=pausing or index == len(observations) - 1)
                    if checkpoint:
                        report['checkpoint_observations'] = index + 1
                dump(directory / 'predictions.json', list(predictions.values()))
                dump(directory / 'progress.json', report)
                if pausing:
                    break
        if report['status'] != 'paused':
            if recording.get('plan_complete', True):
                async def tail_round(remaining):
                    before = set(session.receipts)
                    await settle(session, remaining)
                    report['unmatched_deliveries'].extend(collect_deliveries(
                        session, before, input_to_question, predictions))
                    dump(directory / 'predictions.json', list(predictions.values()))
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
                report.update(questions_answered=sum(p['status'] == 'answered' for p in predictions.values()),
                              model_calls=dict(session.model_calls), **session.skip_report())
            report['status'] = 'completed' if recording.get('plan_complete', True) else 'awaiting_plan_extension'
            await persist(len(observations), required=True)
            report['checkpoint_observations'] = len(observations)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        if audio_source:
            audio_source.close()
        source.close()
        report.update(model_calls=dict(session.model_calls), **session.skip_report())
        await session.close()
        profile.close()
        await foreground.close()
        await workers.close()
        report.update(wall_seconds=previous_wall + time.monotonic() - started,
            segment_wall_seconds=time.monotonic() - started, finished_at=datetime.now(timezone.utc).isoformat())
        dump(directory / 'predictions.json', list(predictions.values()))
        dump(directory / 'report.json', report)
    return list(predictions.values()), report


def seed_tail_for_native(recording):
    """A native continuation uses the immutable seed cursor, not its newest session cursor."""
    count = recording['seed']['prefix_frames']
    flat = [f['id'] for o in recording['observations'] for f in o['frames']]
    seen = set(flat[:count])
    return [{**o, 'frames': [f for f in o['frames'] if f['id'] not in seen]}
            for o in recording['observations'] if o['question_id'] is not None or
            any(f['id'] not in seen for f in o['frames'])], count

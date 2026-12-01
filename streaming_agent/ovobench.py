"""Causal OVO-Bench query/probe replay and the author's released accuracy scorer.

Each released query/probe receives its own fresh Session and a fixed-rate video
prefix. Gold labels and event intervals are exported for scoring, never submitted
to the model. Batches are flushed at the exact query timestamp.
"""
from __future__ import annotations

import copy
import asyncio
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time

from .agent_context import AgentConfig
from .checkpoints import prepare_save
from .estp import SequentialVideo
from .foreground import ForegroundClient
from .runtime import Session
from .settings import profile_store, resolve_settings
from .wearable import dump, settle
from .workers import Workers

GROUPS = {
    'backward': ('EPM', 'ASI', 'HLD'),
    'realtime': ('OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR'),
    'forward': ('REC', 'SSR', 'CRR'),
}
TASK_INSTRUCTIONS = (
    'Observe in order; stay silent with tasks empty before a question. '
    'Register each question with a new task_id. Options: mode=choice, preserve every label; '
    'the submitted answer is one option letter. Counting/binary: mode=question; '
    'the submitted answer is one integer or Yes/No. '
    'Binary questions concern the CURRENT step or evidence available NOW. '
    'Use evidence through the question cutoff. Call at most one tool per turn; '
    'consume its result in a later external observation without using later video as question evidence. '
    'At the end of the video, finish any tool chain at the same cutoff before submitting the answer. '
    'Submit speech.text with that task_id in speech.focus and terminate(task_id) in the SAME response; '
    'only that speech is scored, and the first submission is final. '
    'The footage can be first-person or third-person; ground descriptions in what is visible.'
)


def seconds(value):
    if isinstance(value, str):
        value = sum(float(v) * 60**i for i, v in enumerate(reversed(value.split(':'))))
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('Query time must be finite and nonnegative')
    return value


def load_items(annotation, video_root, constants):
    """Use the official literal prompts without importing model implementations."""
    spec = importlib.util.spec_from_file_location('ovo_official_constants', constants)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = Path(annotation).read_bytes()
    rows = json.loads(data)
    result = []
    for row in rows:
        task = row['task']
        group = next(k for k, tasks in GROUPS.items() if task in tasks)
        video = Path(row['video'])
        if video.is_absolute() or '..' in video.parts:
            raise ValueError('Unsafe annotation video path')
        base = {'meta_id': row['id'], 'task': task, 'group': group,
                'video': row['video'], 'video_path': str(Path(video_root) / video),
                'annotation_sha256': hashlib.sha256(data).hexdigest()}
        if group != 'forward':
            options = '; '.join(f'{chr(65+i)}. {text}' for i, text in enumerate(row['options'])) + ';'
            labels = [chr(65+i) for i in range(len(row['options']))]
            ending = ('Answer with only the option letter (A, B, C, or D).'
                      if len(labels) == 4 else 'Respond with exactly one available option letter.')
            # Newline options keep the current choice-task contract unambiguous;
            # preserve the author's literal template separately for auditing.
            prompt = row['question'] + '\n' + '\n'.join(
                f'{label}. {text}' for label, text in zip(labels, row['options'])) + '\n' + ending
            result.append({**base, 'id': f'ovo_{row["id"]:04d}', 'probe_index': None,
                           'query_time': seconds(row['realtime']),
                           'prompt': prompt,
                           'official_prompt': module.BR_PROMPT_TEMPLATE.format(row['question'], options),
                           'ground_truth': chr(65 + row['gt']),
                           'option_labels': labels})
        else:
            for i, probe in enumerate(row['test_info']):
                if task == 'REC':
                    prompt = module.REC_PROMPT_TEMPLATE.format('How many times did they ' + row['activity'] + '?')
                    truth = probe['count']
                elif task == 'SSR':
                    prompt = module.SSR_PROMPT_TEMPLATE.format(probe['step'])
                    truth = 'Yes' if probe['type'] == 1 else 'No'
                else:
                    prompt = module.CRR_PROMPT_TEMPLATE.format(row['question'])
                    truth = 'Yes' if probe['type'] == 1 else 'No'
                result.append({**base, 'id': f'ovo_{row["id"]:04d}_{i:02d}',
                               'probe_index': i, 'query_time': seconds(probe['realtime']),
                               'prompt': prompt, 'ground_truth': truth,
                               'probe': copy.deepcopy(probe)})
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('Duplicate released query identity')
    return result


def observations(item, *, fps=1, batch=8, source_fps, nframes):
    if type(batch) is not int or batch < 1 or not 0 < fps <= source_fps or nframes < 1:
        raise ValueError('Invalid frame sampling settings')
    cutoff = seconds(item['query_time'])
    duration = nframes / source_fps
    if cutoff > duration + 0.25:
        raise ValueError(f'Query time {cutoff} exceeds video duration {duration}')
    frames = []
    for i in range(math.floor(cutoff * fps + 1e-8) + 1):
        tick = i / fps
        index = math.floor(tick * source_fps + 1e-8)
        if index >= nframes:
            continue
        if not frames or index > frames[-1]['index']:
            frames.append({'time': tick, 'index': index, 'source_time': index / source_fps})
    result = [{'video_time': chunk[-1]['time'], 'frames': chunk, 'text': None}
              for start in range(0, len(frames), batch) if (chunk := frames[start:start+batch])]
    if not result:
        result = [{'video_time': cutoff, 'frames': [], 'text': None}]
    result[-1].update(video_time=cutoff, text=item['prompt'])
    return result


def link_assets(directory, pool):
    """Keep all paths/bytes, sharing immutable SHA-named media on the same disk."""
    pool = Path(pool)
    pool.mkdir(parents=True, exist_ok=True)
    for folder in [Path(directory) / 'trace/assets', Path(directory) / 'evidence']:
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if not re.fullmatch('[0-9a-f]{64}', path.name) or not path.is_file():
                continue
            target = pool / path.name
            if target.exists() and os.path.samefile(path, target):
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != path.name:
                raise ValueError('Immutable media digest mismatch: ' + str(path))
            try:
                os.link(path, target)
            except FileExistsError:
                if target.stat().st_size != path.stat().st_size or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise ValueError('Shared media collision')
                temporary = path.with_name(path.name + f'.link-{os.getpid()}')
                os.link(target, temporary)
                temporary.replace(path)


def format_valid(item, text):
    if item['group'] != 'forward':
        return text.strip() in item['option_labels']
    if item['task'] == 'REC':
        return re.fullmatch(r'\d+', text.strip()) is not None
    return text.strip() in {'Yes', 'No', 'Y', 'N'}


async def run_item(item, settings, directory, *, timeout=30*86400, resume_from=None,
                   shared_assets=None, stop_file=None, minimum_free_bytes=25*2**30):
    directory = Path(directory)
    if (directory / 'report.json').exists():
        raise FileExistsError('Preserve previous results; use a fresh attempt directory')
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'benchmark': 'ovobench', 'id': item['id'], 'task': item['task'], 'group': item['group'],
              'video': item['video'], 'query_time': item['query_time'], 'status': 'running',
              'observations': [], 'inference_seconds': 0.0, 'observations_done': 0, 'frames_seen': 0,
              'audio': 'disabled; released OVO benchmark is visual',
              'protocol': 'independent_session_per_released_query_or_probe; fixed_fps_causal_prefix'}
    prediction = {'id': item['id'], 'meta_id': item['meta_id'], 'probe_index': item['probe_index'],
                  'task': item['task'], 'group': item['group'], 'response': '', 'utterances': []}
    session = foreground = workers = profile = reader = None
    try:
        settings = resolve_settings(settings, benchmark='ovobench')
        settings['foreground']['task_instructions'] = TASK_INSTRUCTIONS
        settings['transcription'] = None
        settings['profile_memory'] = {'directory': str(directory / 'profile'), 'profile_id': 'sample'}
        cfg = AgentConfig(**settings['runtime'])
        reader = SequentialVideo(item['video_path'])
        plan = observations(item, fps=settings['sampling']['fps'], batch=cfg.input_buffer_frames,
                            source_fps=reader.fps, nframes=reader.nframes)
        # Scoring-only labels do not occur anywhere in this observation plan.
        dump(directory / 'observation_plan.json', plan)
        foreground = ForegroundClient(settings['foreground'])
        workers = Workers(settings, directory / 'evidence')
        profile = profile_store(settings, directory / 'profile')
        session = Session('sample', foreground, workers, directory / 'trace', cfg, profiles=profile)
        report.update(expected_observations=len(plan), expected_frames=sum(len(o['frames']) for o in plan),
                      source_fps=reader.fps, source_frames=reader.nframes,
                      sample_fps=settings['sampling']['fps'], input_buffer_frames=cfg.input_buffer_frames,
                      context_frame_budget=cfg.context_frame_budget, model=foreground.model,
                      temperature=foreground.temperature, memory_on_rotation=cfg.memory_on_rotation,
                      annotation_sha256=item['annotation_sha256'])
        dump(directory / 'execution_settings.json', {'runtime': vars(cfg), 'sampling': settings['sampling'],
             'foreground': {k: settings['foreground'].get(k) for k in ['model', 'base_url', 'temperature',
                'image_transport', 'max_tokens', 'enable_thinking', 'task_instructions']},
             'source_files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}})
        cursor = 0
        contract = hashlib.sha256(json.dumps({'id': item['id'], 'plan': plan}, sort_keys=True).encode()).hexdigest()
        if resume_from:
            saved = session.restore_checkpoint(resume_from)
            if saved['contract'] != contract:
                raise ValueError('Cannot resume a changed OVO query or frame plan')
            report.update(saved['report'])
            report.update(status='running', resumed_from=str(resume_from))
            prediction, cursor = saved['prediction'], saved['next_observation']
            from .answer_selection import first_submission
            submitted=first_submission(session, {uid for uid, source in session.inputs.items()
                                                 if source['text'] == item['prompt']})
            prediction['utterances']=[submitted['text']] if submitted else []
            prediction['response']=submitted['text'].strip() if submitted else ''
        from .answer_selection import POLICY
        report['answer_policy']=POLICY
        async def persist(index, *, required=False):
            waiting = time.monotonic()
            try:
                remaining = None if timeout is None else max(0, timeout-report['inference_seconds'])
                if not await prepare_save(session, wait=required, timeout=remaining):
                    return None
            finally:
                if required:
                    report['inference_seconds'] += time.monotonic()-waiting
            return await session.save_checkpoint(directory / 'checkpoints/latest.json', progress={
                'contract':contract, 'next_observation':index, 'report':report, 'prediction':prediction})
        for index in range(cursor, len(plan)):
            observation = plan[index]
            frames = reader.load(observation['frames'])
            skips_before = len(session.skipped_turns)
            begin = time.monotonic()
            remaining = None if timeout is None else timeout - report['inference_seconds']
            if remaining is not None and remaining <= 0:
                raise TimeoutError('Per-query inference budget exhausted')
            try:
                async with asyncio.timeout(remaining):
                    await session.submit(frames=frames, text=observation['text'], video_time=observation['video_time'],
                                         request_id=f'observation-{index}', end_of_stream=index+1==len(plan))
                    replies = await settle(session, None if remaining is None else remaining-(time.monotonic()-begin),terminal_only=True)
            finally:
                report['inference_seconds'] += time.monotonic() - begin
            if observation['text'] is not None:
                if replies and not prediction['utterances']:
                    prediction['utterances']=[replies[0]]
                    prediction['response']=replies[0].strip()
            elif replies:
                report.setdefault('unprompted_utterances', []).append({'time': observation['video_time'], 'replies': replies})
            report['observations'].append({'index': index, 'video_time': observation['video_time'],
                'frame_ids': [f.id for f in frames], 'frame_source_times': [f.video_time for f in frames],
                'question_presented': observation['text'] is not None, 'utterances': replies,
                'foreground_turns': session.turn_count,
                'skipped_turn_ids': [s['turn_id'] for s in session.skipped_turns[skips_before:]],
                'elapsed_seconds': time.monotonic()-begin})
            report.update(observations_done=index+1, frames_seen=report['frames_seen']+len(frames),
                          last_video_time=observation['video_time'], **session.skip_report())
            dump(directory / 'prediction.json', prediction)
            dump(directory / 'progress.json', report)
            pausing = bool(stop_file and Path(stop_file).exists()) or __import__('shutil').disk_usage(directory).free < minimum_free_bytes
            if pausing and index+1<len(plan):
                report['status'] = 'paused'
            if index+1<len(plan) and ((index+1) % 16 == 0 or pausing):
                await persist(index+1, required=pausing)
                if shared_assets:
                    link_assets(directory, shared_assets)
            if pausing and index+1<len(plan):
                report['status'] = 'paused'
                break
        else:
            async def tail_round(remaining):
                await settle(session, remaining, terminal_only=True)
                from .answer_selection import first_submission
                submitted=first_submission(session, {uid for uid, source in session.inputs.items()
                                                     if source['text'] == item['prompt']})
                if submitted:
                    prediction['utterances']=[submitted['text']]
                    prediction['response']=submitted['text'].strip()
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
                report['inference_seconds'] += time.monotonic()-tail_started
            report.update(status='completed', answer_empty=not bool(prediction['response']),
                          answer_format_valid=format_valid(item, prediction['response']))
            await persist(len(plan), required=True)
    except Exception as exc:
        report.update(status='failed', error_code=getattr(exc, 'code', 'evaluation_error'),
                      error=f'{type(exc).__name__}: {exc}')
    finally:
        if session:
            report.update(**session.skip_report(), model_calls=session.model_calls,
                          tool_errors=[{'id': j['id'], 'kind': j['kind'], 'error': j.get('error')}
                                       for j in session.jobs.values() if j['status'] == 'failed'])
            await session.close()
        if reader:
            reader.close()
        if profile:
            profile.close()
        if foreground:
            await foreground.close()
        if workers:
            await workers.close()
        if shared_assets:
            link_assets(directory, shared_assets)
        report['wall_seconds'] = time.monotonic()-started
        dump(directory / 'prediction.json', prediction)
        dump(directory / 'report.json', report)
    return prediction, report


def official_scores(items, predictions, evaluator):
    """Apply the released literal scorer; do not repair/guess answer text."""
    spec = importlib.util.spec_from_file_location('ovo_official_scorer', evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scorer = module.OVOBenchOfflineScore(None, None)
    results = {group: [] for group in GROUPS}
    for item in items:
        text = predictions.get(item['id'], {}).get('response')
        if item['group'] != 'forward':
            row = {'id': item['meta_id'], 'task': item['task'], 'response': text,
                   'ground_truth': item['ground_truth']}
        else:
            row = {'id': item['meta_id'], 'task': item['task'],
                   'test_info': [{**item['probe'], 'response': text}]}
        results[item['group']].append(row)
    groups, subtasks = {}, {}
    for group, rows in results.items():
        _, scores = (scorer.calculate_score_forward(rows) if group == 'forward'
                     else scorer.calculate_score_backward_realtime(rows))
        for task in GROUPS[group]:
            values = scores.get(task, [])
            subtasks[task] = {'queries': len(values), 'correct': sum(values),
                             'accuracy': 100 * sum(values)/len(values) if values else None}
        available = [subtasks[task]['accuracy'] for task in GROUPS[group] if subtasks[task]['queries']]
        groups[group] = {'covered_tasks': len(available), 'total_tasks': len(GROUPS[group]),
                         'accuracy': sum(available)/len(available) if available else None}
    complete_coverage = all(g['covered_tasks'] == g['total_tasks'] for g in groups.values())
    return {'metric': 'official subtask accuracy -> group macro -> three-group macro',
            'evaluator': str(evaluator), 'evaluator_sha256': hashlib.sha256(Path(evaluator).read_bytes()).hexdigest(),
            'subtasks': subtasks, 'groups': groups,
            'total_accuracy': sum(g['accuracy'] for g in groups.values())/3 if complete_coverage else None,
            'all_task_types_covered': complete_coverage,
            'scored_queries': len(items), 'llm_judge': 'not_required'}

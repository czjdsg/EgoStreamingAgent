"""One-time, read-only migration of pre-checkpoint passive EgoLifeQA traces.

Only silent pre-question prefixes are accepted. General task/ASR recovery uses
native checkpoints, never inferred state from incomplete legacy diagnostics.
"""
import copy
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .agent_context import AgentConfig, PromptHistory
from .checkpoints import hydrate, prompt_digest
from .memory_schema import memory_ids
from .observations import job_record
from .runtime import Session
from .workers import Workers


def read(path):
    return json.loads(Path(path).read_text())


def reverse_events(path):
    with Path(path).open('rb') as stream:
        position = stream.seek(0, 2)
        buffer = b''
        while position:
            size = min(position, 1024**2)
            position -= size
            stream.seek(position)
            chunks = (stream.read(size) + buffer).split(b'\n')
            buffer = chunks[0]
            for raw in reversed(chunks[1:]):
                if raw and raw[:1] == b'{':
                    yield raw
        if buffer:
            yield buffer


async def migrate_passive(directory, destination, settings, question, plan):
    directory, destination = Path(directory), Path(destination)
    if destination.exists():
        raise FileExistsError('Never replace a prior migration')
    old = read(directory / 'trace/state.json')
    report = read(directory / 'report.json') if (directory / 'report.json').exists() else read(directory / 'progress.json')
    cursor = report['observations_done']
    assert 0 < cursor < len(plan['observations'])
    assert not any(o['question'] for o in plan['observations'][:cursor]), 'Legacy migration is pre-question only'
    assert not old['instructions'] and not old['pending_input_ids']
    assert old['audio_input']['mode'] == 'disabled'
    assert not old['memory_schedule']['pending_frame_ids']
    assert all(j['kind'] == 'memory_index' and j['status'] in {'completed', 'failed', 'cancelled', 'stale'} for j in old['jobs'])
    cutoff = plan['observations'][cursor - 1]['video_time']
    assert report['last_video_time'] == cutoff
    last = old['last_decision']
    turn = last['id']
    accepted = last['status'] == 'ok'
    request = response = None
    needed = {j['id'] for j in old['jobs'] if j.get('truncated')}
    results = {}
    for raw in reverse_events(directory / 'trace/events.jsonl'):
        if not any(k in raw[:280] for k in (b'"foreground_request"', b'"http_response"', b'"worker_result"')):
            continue
        event = json.loads(raw)
        if event['event'] == 'worker_result' and event['job_id'] in needed:
            results[event['job_id']] = hydrate(event['result'], directory / 'trace')
            needed.remove(event['job_id'])
        if event.get('turn_id') == turn:
            if request is None and event['event'] == 'foreground_request':
                request = event
            if response is None and event['event'] == 'http_response' and event.get('module') == 'foreground' and event['status_code'] == 200:
                response = event['response']['choices'][0]['message']['content']
        if request is not None and (response is not None or not accepted) and not needed:
            break
    assert request is not None and not needed
    messages = hydrate(request['messages'][1:], directory / 'trace')
    def data(message):
        value = message['content']
        return json.loads(value[0]['text'] if isinstance(value, list) else value)
    while messages and messages[-1]['role'] == 'user' and 'protocol_error' in data(messages[-1]):
        messages.pop()
    if accepted:
        assert response is not None and messages[-1]['role'] == 'user'
        messages.append({'role': 'assistant', 'content': response})
    else:
        # Invalid output and its current observation were never committed.
        while messages and messages[-1]['role'] == 'user':
            messages.pop()
    assert len(messages) % 2 == 0
    config = AgentConfig(**settings['runtime'])
    class NoInference:
        async def act(self, messages):
            raise AssertionError('Legacy migration must not call a model')
    workers = Workers(settings, destination / 'evidence')
    session = Session(old['session_id'], NoInference(), workers, destination / 'trace', config)
    try:
        with closing(sqlite3.connect('file:' + str(directory / 'evidence/evidence.sqlite') + '?mode=ro', uri=True)) as source:
            source.backup(workers.memory.db)
        max_time = workers.memory.db.execute('SELECT max(available_at) FROM hm_frames WHERE session=?', (session.id,)).fetchone()[0]
        assert max_time is None or max_time <= cutoff, 'Database is ahead of the last complete batch; pause at a stable boundary'
        jobs = {}
        for j in old['jobs']:
            job = {k: copy.deepcopy(v) for k, v in j.items() if k not in {'result_preview', 'result_chars', 'truncated'}}
            if j['id'] in results:
                job['result'] = results[j['id']]
            elif j.get('result_preview'):
                job['result'] = json.loads(j['result_preview'])
            jobs[j['id']] = job
        session.jobs = jobs
        checkpoint = copy.deepcopy(old['context']['checkpoint'])
        checkpoint_time = checkpoint['cutoff'] if checkpoint else -1
        known = {'tasks': {}, 'task_sources': {}, 'jobs': {
            ident: job_record(job, config.result_preview_chars) for ident, job in jobs.items() if job['video_time'] < checkpoint_time},
            'restore_jobs': set(), 'audio': None, 'memory': {}, 'memory_index': [],
            'cutoff': checkpoint_time, 'memory_state': None, 'memory_tree': None,
            'recent_dialogue': [], 'memory_refs': [], 'visible_memory_refs': []}
        history = PromptHistory(config)
        history.checkpoint = checkpoint
        history.version = checkpoint['version'] if checkpoint else 0
        history.compacted_knowledge = copy.deepcopy(known)
        refs = set()
        for i in range(0, len(messages), 2):
            observation, assistant = messages[i:i + 2]
            assert observation['role'] == 'user' and assistant['role'] == 'assistant'
            delta = data(observation)
            assert delta['time'] <= cutoff and not delta.get('user')
            known['cutoff'] = delta['time']
            known['memory_state'] = copy.deepcopy(delta.get('memory_state'))
            known['memory_tree'] = copy.deepcopy(delta.get('memory_tree'))
            for name in ('memory_state', 'memory_tree'):
                refs.update(memory_ids(delta.get(name, {})))
            for row in delta.get('jobs', []):
                known['jobs'].setdefault(row['id'], {}).update(copy.deepcopy(row))
                if row.get('status') == 'completed':
                    refs.update(memory_ids(row.get('result', {})))
            known['memory_refs'] = sorted(refs)
            fids = [b['frame_id'] for b in observation['content'] if b.get('type') == 'image_url']
            history.turns.append({'cutoff': delta['time'], 'frame_ids': fids,
                'knowledge': copy.deepcopy(known), 'messages': [observation, assistant]})
        assert history.frame_ids() == set(old['context']['resident_frame_ids'])
        assert len(history.turns) == old['context']['retained_turns']
        history.consumed_results = {j['id']: j['video_time'] for j in jobs.values() if j['video_time'] < cutoff}
        for value in known['jobs'].values():
            if value.get('status') == 'completed':
                history.consumed_results[value['id']] = min(cutoff, value['video_time'])
        session.prompt = history
        session.video_time = cutoff
        session.turn_count = old['turn_count']
        session.work_seq = old['turn_count']
        session.model_calls = old['model_calls']
        session.tool_count = max((int(j['id'].removeprefix('tool_')) for j in jobs.values()), default=0)
        session.frame_hashes = {row['id']: (row['ts'], row['sha256']) for row in workers.memory.db.execute(
            'SELECT id,ts,sha256 FROM frames WHERE session=? AND available_at<=?', (session.id, cutoff))}
        session.memory_schedule.seen = set(session.frame_hashes)
        session.memory_schedule.covered_through = old['memory_schedule']['covered_through']
        session.last_decision = {'id': f'r{session.turn_count}', 'status': 'ok', 'restored_legacy_prefix': True}
        assert len(session.frame_hashes) == report['frames_seen']
        progress = {'benchmark': 'EgoLifeQA', 'id': question['id'], 'next_observation': cursor,
            'plan_sha256': hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
            'question_sha256': hashlib.sha256(json.dumps(question, sort_keys=True).encode()).hexdigest(),
            'report': report, 'prediction': read(directory / 'prediction.json'), 'verified_clips': []}
        result = await session.save_checkpoint(destination / 'checkpoints/latest.json', progress=progress)
        provenance = {'source_directory': str(directory), 'native_checkpoint': result['path'],
            'resumed_observations': cursor, 'resumed_frames': report['frames_seen'], 'video_time': cutoff,
            'retained_context_frames': len(history.frame_ids()), 'prompt_sha256': prompt_digest(history),
            'source_messages_preserved': True, 'task_state': 'Verified empty pre-question prefix',
            'legacy_request_fingerprint_table': 'Not recorded; historical requests are not re-submitted. Future native checkpoints preserve it.',
            'model_calls': 0, 'database_future_records': 0}
        (destination / 'migration.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n')
        return provenance
    finally:
        await session.close()
        await workers.close()

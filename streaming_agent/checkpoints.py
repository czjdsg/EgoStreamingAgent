"""Checksummed, atomic checkpoints of idle sessions and their SQLite databases.

No executable serialization or automatic replay of in-flight tools. Completed
results are restored from the checkpoint. Save only while inference, tools and
transcription are idle.
"""
from __future__ import annotations

import base64
import copy
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import uuid

from .agent_context import PromptHistory
from .agent_protocol import PROTOCOL_VERSION
from .types import Frame

FORMAT = 1
FIELDS = (
    'video_time', 'pending_frames', 'frame_hashes', 'audio_hashes',
    'derived_frame_metadata', 'inputs', 'handled_inputs', 'requests',
    'instructions', 'receipts', 'dialogue', 'prompt', 'memory_flush_requested',
    'generation', 'work_seq', 'turn_count', 'event_count', 'answer_count',
    'tool_count', 'model_calls', 'internal_turns', 'question_continuations',
    'last_decision', 'skipped_turns', 'reasons',
)
ASR_FIELDS = ('entries', 'revisions', 'identities', 'segment', 'start', 'end', 'pcm', 'source_ids')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def prompt_digest(history):
    return hashlib.sha256(json_text(history.messages()).encode()).hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temporary.open('w') as stream:
        stream.write(json_text(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def encode(value):
    if isinstance(value, PromptHistory):
        return {'_checkpoint_type': 'history', 'value': encode({
            k: getattr(value, k) for k in ('turns', 'checkpoint', 'version', 'compacted_knowledge', 'consumed_results')})}
    if isinstance(value, Frame):
        return {'_checkpoint_type': 'frame', 'value': encode(value.to_dict())}
    if isinstance(value, set):
        return {'_checkpoint_type': 'set', 'value': [encode(v) for v in sorted(value)]}
    if isinstance(value, tuple):
        return {'_checkpoint_type': 'tuple', 'value': [encode(v) for v in value]}
    if isinstance(value, bytes):
        return {'_checkpoint_type': 'bytes', 'value': base64.b64encode(value).decode()}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError('Unsupported checkpoint value: ' + type(value).__name__)


def hydrate(value, assets):
    """Resolve only verified local media assets recorded in a checkpoint/trace."""
    if isinstance(value, dict):
        if {'asset', 'sha256', 'mime_type'}.issubset(value) and value['mime_type'].startswith(('image/', 'audio/')):
            path = (Path(assets) / value['asset']).resolve()
            if not path.is_relative_to(Path(assets).resolve()):
                raise ValueError('Media asset escapes checkpoint origin')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != value['sha256']:
                raise ValueError('Checkpoint media asset checksum mismatch')
            return 'data:' + value['mime_type'] + ';base64,' + base64.b64encode(raw).decode()
        return {k: hydrate(v, assets) for k, v in value.items()}
    if isinstance(value, list):
        return [hydrate(v, assets) for v in value]
    return value


def decode(value, config):
    if isinstance(value, dict):
        kind = value.get('_checkpoint_type')
        if kind and set(value) == {'_checkpoint_type', 'value'}:
            raw = value['value']
            if kind == 'bytes':
                return base64.b64decode(raw, validate=True)
            raw = decode(raw, config)
            if kind == 'frame':
                return Frame(**raw)
            if kind == 'history':
                history = PromptHistory(config)
                history.__dict__.update(raw)
                return history
            if kind == 'set':
                return set(raw)
            if kind == 'tuple':
                return tuple(raw)
            raise ValueError('Unknown checkpoint type: ' + kind)
        return {k: decode(v, config) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v, config) for v in value]
    return value


def assert_idle(session):
    if session.closed:
        raise ValueError('Checkpoint requires an open session')
    running = [v for v in (session.runner, session.inflight,
        session.transcription.runner if session.transcription else None) if v and not v.done()]
    if running or any(j['status'] in {'queued', 'running'} for j in session.jobs.values()):
        raise ValueError('Checkpoint requires idle inference and tools; settle the session first')
    if session.transcription and session.transcription.queue:
        raise ValueError('Checkpoint requires an empty ASR queue')


def databases(session):
    memory = getattr(session.workers, 'memory', None)
    return {k: v for k, v in {'memory': getattr(memory, 'db', None),
                             'profile': getattr(session.profiles, 'db', None)}.items() if v is not None}


def save(session, path, progress=None):
    assert_idle(session)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = 'snapshot-' + uuid.uuid4().hex
    staging = path.parent / ('.' + name)
    staging.mkdir()
    try:
        files = {}
        for kind, connection in databases(session).items():
            target = staging / (kind + '.sqlite')
            with closing(sqlite3.connect(target)) as destination:
                connection.backup(destination)
            with target.open('rb') as stream:
                os.fsync(stream.fileno())
            files[kind] = {'file': target.name, 'sha256': digest(target)}
        fields = {k: getattr(session, k) for k in FIELDS}
        fields['jobs'] = {k: {n: v for n, v in j.items() if n != 'future'} for k, j in session.jobs.items()}
        fields['memory_schedule'] = vars(session.memory_schedule)
        fields['capture_clock'] = vars(session.capture_clock)
        fields['transcription'] = {k: getattr(session.transcription, k) for k in ASR_FIELDS} if session.transcription else None
        state = {'format': FORMAT, 'protocol_version': PROTOCOL_VERSION,
            'session_id': session.id, 'config': vars(session.config),
            'system_settings': session.system_settings, 'fields': encode(fields),
            'progress': progress or {}, 'prompt_sha256': prompt_digest(session.prompt),
            'assets_directory': str(session.trace.directory.resolve()),
            'created_at': datetime.now(timezone.utc).isoformat(), 'databases': files}
        state = session.trace.externalize(state)
        media = set()
        def collect(value):
            if isinstance(value, dict):
                if {'asset', 'sha256', 'mime_type'}.issubset(value):
                    media.add(value['asset'])
                for child in value.values():
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)
        collect(state)
        for relative in media:
            with (session.trace.directory / relative).open('rb') as stream:
                os.fsync(stream.fileno())
        # Assets have immutable names; sync new assets before publishing references.
        assets = session.trace.directory / 'assets'
        if assets.exists():
            sync_directory(assets)
        write_json(staging / 'state.json', state)
        published = path.parent / name
        staging.rename(published)
        write_json(path, {'format': FORMAT, 'snapshot': name, 'state_sha256': digest(published / 'state.json')})
        # A previously committed generation remains available during every write.
        generations = sorted(path.parent.glob('snapshot-*'), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in generations[2:]:
            shutil.rmtree(old)
        return {'path': str(path.resolve()), 'video_time': session.video_time,
                'turn_count': session.turn_count, 'progress': progress or {}}
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def load(path):
    path = Path(path)
    pointer = json.loads(path.read_text())
    if pointer['format'] != FORMAT or Path(pointer['snapshot']).name != pointer['snapshot']:
        raise ValueError('Invalid checkpoint pointer')
    folder = path.parent / pointer['snapshot']
    if digest(folder / 'state.json') != pointer['state_sha256']:
        raise ValueError('Checkpoint state checksum mismatch')
    state = json.loads((folder / 'state.json').read_text())
    if state['format'] != FORMAT or state['protocol_version'] != PROTOCOL_VERSION:
        raise ValueError('Unsupported checkpoint protocol')
    for entry in state['databases'].values():
        if Path(entry['file']).name != entry['file'] or digest(folder / entry['file']) != entry['sha256']:
            raise ValueError('Checkpoint database checksum mismatch')
    return folder, state


def restore(session, path):
    folder, state = load(path)
    if session.id != state['session_id'] or session.system_settings != state['system_settings']:
        raise ValueError('Restored session identity/features must match checkpoint')
    allowed = {'skip_invalid_turns', 'model_timeout', 'worker_timeout', 'max_attempts'}
    if any(vars(session.config).get(k) != v for k, v in state['config'].items() if k not in allowed):
        raise ValueError('Resume cannot change sampling/context/task configuration')
    fields = decode(hydrate(state['fields'], state['assets_directory']), session.config)
    if prompt_digest(fields['prompt']) != state['prompt_sha256']:
        raise ValueError('Restored prompt is not byte-identical')
    destinations = databases(session)
    if set(destinations) != set(state['databases']):
        raise ValueError('Resume requires the same memory/profile stores')
    for kind, entry in state['databases'].items():
        with closing(sqlite3.connect('file:' + str(folder / entry['file']) + '?mode=ro', uri=True)) as source:
            source.backup(destinations[kind])
    schedule, clock, asr = (fields.pop(k) for k in ('memory_schedule', 'capture_clock', 'transcription'))
    for key, value in fields.items():
        setattr(session, key, value)
    session.memory_schedule.__dict__.update(schedule)
    session.capture_clock.__dict__.update(clock)
    if bool(asr is not None) != bool(session.transcription):
        raise ValueError('Resume requires the same ASR setting')
    if asr is not None:
        for key, value in asr.items():
            setattr(session.transcription, key, value)
    session.closed = False
    session.last_observation_call = 0
    session.trace.emit('session_restored', checkpoint=str(Path(path).resolve()),
        video_time=session.video_time, turn_count=session.turn_count,
        original_trace=state['assets_directory'], prompt_sha256=state['prompt_sha256'])
    session._checkpoint()
    return copy.deepcopy(state['progress'])

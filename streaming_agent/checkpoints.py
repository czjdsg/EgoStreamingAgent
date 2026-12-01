"""Checksummed, atomic checkpoints of idle sessions and their SQLite databases.

No executable serialization or automatic replay of in-flight tools. Completed
results are restored from the checkpoint. Save only while inference, tools and
transcription are idle.
"""
from __future__ import annotations

import base64
import asyncio
import copy
from contextlib import closing, contextmanager
import fcntl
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
    'end_of_stream', 'end_of_stream_done',
)
ASR_FIELDS = ('entries', 'revisions', 'identities', 'segment', 'start', 'end', 'pcm', 'source_ids')
# These are content-addressed caches or store compatibility metadata, not
# session-owned journal rows. Never replace or delete their live contents.
GLOBAL_MEMORY_TABLES = {'ego_meta', 'am_vectors', 'hm_vectors'}


def identifier(value):
    return '"' + value.replace('"', '""') + '"'


def table_layouts(connection):
    result = {}
    for name, _ in connection.execute(
        "SELECT name,sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ):
        columns = list(connection.execute('PRAGMA table_info(' + identifier(name) + ')'))
        primary = [row for row in columns if row[5]]
        counter = primary[0][1] if len(primary) == 1 and primary[0][2].upper() == 'INTEGER' else None
        result[name] = {'columns': [row[1] for row in columns], 'counter': counter}
    return result


def database_scope(session, kind):
    if kind == 'memory':
        return {'column': 'session', 'value': session.id}
    if kind == 'profile':
        return {'column': 'profile', 'value': session.profiles.profile_id}
    raise ValueError('Unknown checkpoint database kind: ' + kind)


def prune_snapshot(connection, kind, scope):
    """A session checkpoint contains no other session/profile journal rows."""
    connection.execute('PRAGMA secure_delete=ON')
    for table, layout in table_layouts(connection).items():
        if scope['column'] in layout['columns']:
            connection.execute('DELETE FROM ' + identifier(table) + ' WHERE '
                               + identifier(scope['column']) + ' IS NOT ?', (scope['value'],))
        elif kind != 'memory' or table not in GLOBAL_MEMORY_TABLES:
            raise ValueError('Cannot determine checkpoint ownership of table: ' + table)
    connection.commit()
    # Remove freed pages so unrelated session text is not retained in the file.
    connection.execute('VACUUM')


def checkpoint_references(directory):
    """Protect every same-directory pointer, including aliases of a snapshot.

    Ambiguous JSON files or an unreadable candidate suppress cleanup. Cleanup
    is optional; guessing about ownership must never invalidate a pointer.
    """
    referenced = set()
    for candidate in directory.iterdir():
        if not candidate.is_file():
            continue
        try:
            with candidate.open('rb') as stream:
                raw = stream.read(16385)
            if len(raw) > 16384:
                if not raw.lstrip() or raw.lstrip().startswith(b'{'):
                    return None
                continue
            pointer = json.loads(raw)
        except (UnicodeError, ValueError):
            continue
        except OSError:
            return None
        if isinstance(pointer, dict) and pointer.get('format') == FORMAT:
            snapshot = pointer.get('snapshot')
            if isinstance(snapshot, str) and Path(snapshot).name == snapshot:
                referenced.add(snapshot)
    return referenced


def clean_generations(path, owner, current, previous):
    try:
        referenced = checkpoint_references(path.parent)
        if referenced is None:
            return
        # Old unowned snapshot names are deliberately left alone. A new pointer
        # never assumes ownership of an older pointer's checkpoint generations.
        generations = list(path.parent.glob('snapshot-' + owner + '-*'))
        keep = {current, previous}
        for old in generations:
            if old.name not in keep and old.name not in referenced and old.is_dir() and not old.is_symlink():
                shutil.rmtree(old)
    except OSError:
        # Publication already committed. A cleanup race or permissions error
        # cannot turn a successful checkpoint into a reported failed save.
        return


def prepare_restore(source, destination, kind, scope, entry):
    """Validate and materialize a scoped restore before changing live stores."""
    saved_scope = entry.get('scope')
    if saved_scope is not None and saved_scope != scope:
        raise ValueError('Checkpoint database ownership does not match this session/profile')
    source_tables, target_tables = table_layouts(source), table_layouts(destination)
    if kind == 'profile' and saved_scope is None:
        # Legacy snapshots did not record which configured profile was active.
        profiles = set()
        for table, layout in source_tables.items():
            if 'profile' in layout['columns']:
                profiles.update(row[0] for row in source.execute(
                    'SELECT DISTINCT profile FROM ' + identifier(table)))
        if profiles and profiles != {scope['value']}:
            raise ValueError('Legacy checkpoint has an ambiguous profile scope')
    plans = []
    for table, layout in source_tables.items():
        if table not in target_tables or layout['columns'] != target_tables[table]['columns']:
            raise ValueError('Checkpoint database schema differs: ' + table)
        scoped = scope['column'] in layout['columns']
        if not scoped and (kind != 'memory' or table not in GLOBAL_MEMORY_TABLES):
            raise ValueError('Cannot determine checkpoint ownership of table: ' + table)
        query = 'SELECT ' + ','.join(map(identifier, layout['columns'])) + ' FROM ' + identifier(table)
        params = ()
        if scoped:
            query += ' WHERE ' + identifier(scope['column']) + '=?'
            params = (scope['value'],)
        if layout['counter']:
            query += ' ORDER BY ' + identifier(layout['counter'])
        rows = [tuple(row) for row in source.execute(query, params)]
        if table == 'ego_meta':
            for key, value in rows:
                current = destination.execute('SELECT value FROM ego_meta WHERE key=?', (key,)).fetchone()
                if current is not None and current[0] != value:
                    raise ValueError('Shared memory store metadata differs: ' + key)
        plans.append({'table': table, 'columns': layout['columns'], 'counter': layout['counter'],
                      'scoped': scoped, 'rows': rows})
    if kind == 'profile':
        # Profiles are durable user state shared across sessions. Existing
        # values OR a change log (including forget operations) are authoritative.
        # Hydrate only an empty profile during migration to a fresh store.
        for table, layout in target_tables.items():
            if 'profile' in layout['columns'] and destination.execute(
                'SELECT 1 FROM ' + identifier(table) + ' WHERE profile=? LIMIT 1',
                (scope['value'],)).fetchone():
                return None
    return {'connection': destination, 'kind': kind, 'scope': scope,
            'tables': target_tables, 'plans': plans}


def apply_restore(plan):
    connection, scope = plan['connection'], plan['scope']
    for table, layout in plan['tables'].items():
        if scope['column'] in layout['columns']:
            connection.execute('DELETE FROM ' + identifier(table) + ' WHERE '
                               + identifier(scope['column']) + '=?', (scope['value'],))
    for table in plan['plans']:
        names, rows = list(table['columns']), table['rows']
        counter = table['counter']
        if counter and table['scoped'] and rows:
            index = names.index(counter)
            # A fresh destination may have allocated the same surrogate IDs to
            # another session. Rebase the whole source table in original order,
            # rather than corrupting that session or reversing version order.
            collision = False
            for start in range(0, len(rows), 500):
                ids = [row[index] for row in rows[start:start+500]]
                query = 'SELECT 1 FROM ' + identifier(table['table']) + ' WHERE '
                query += identifier(counter) + ' IN (' + ','.join('?' for _ in ids) + ') LIMIT 1'
                if connection.execute(query, ids).fetchone():
                    collision = True
                    break
            if collision:
                names.pop(index)
                rows = [row[:index] + row[index+1:] for row in rows]
        if rows:
            verb = 'INSERT INTO ' if table['scoped'] else 'INSERT OR IGNORE INTO '
            query = verb + identifier(table['table']) + ' (' + ','.join(map(identifier, names)) + ')'
            query += ' VALUES (' + ','.join('?' for _ in names) + ')'
            connection.executemany(query, rows)


def restore_databases(plans):
    """Rollback all store writes on validation/application errors."""
    plans = [plan for plan in plans if plan is not None]
    savepoints = []
    try:
        for plan in plans:
            name = 'checkpoint_restore_' + uuid.uuid4().hex
            plan['connection'].execute('SAVEPOINT ' + name)
            savepoints.append((plan['connection'], name))
        for plan in plans:
            apply_restore(plan)
    except BaseException:
        for connection, name in reversed(savepoints):
            connection.execute('ROLLBACK TO ' + name)
            connection.execute('RELEASE ' + name)
        raise
    else:
        for connection, name in reversed(savepoints):
            connection.execute('RELEASE ' + name)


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
    running = [v for v in (session.runner, session.inflight, session.window_review, session.window_archive,
        session.transcription.runner if session.transcription else None) if v and not v.done()]
    if running or any(j['status'] in {'queued', 'running'} for j in session.jobs.values()):
        raise ValueError('Checkpoint requires idle inference and tools; settle the session first')
    if session.transcription and session.transcription.queue:
        raise ValueError('Checkpoint requires an empty ASR queue')


async def prepare_save(session, *, wait=False, timeout=None):
    """Defer periodic saves, or finish current work for a pause/final save.

    Waiting never acknowledges speech or supplies a new observation. Completed
    tools remain passive until the caller supplies its next external input.
    """
    if session.closed:
        raise ValueError('Checkpoint requires an open session')
    try:
        assert_idle(session)
        return True
    except ValueError:
        if not wait:
            session.trace.emit('checkpoint_deferred', reason='asynchronous_work_pending',
                               video_time=session.video_time)
            return False
    try:
        async with asyncio.timeout(timeout):
            while True:
                pending = [job.get('future') for job in session.jobs.values()]
                pending += [session.runner, session.inflight, session.window_review, session.window_archive,
                            session.transcription.runner if session.transcription else None]
                pending = {future for future in pending if future and not future.done()}
                if not pending:
                    assert_idle(session)
                    return True
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
    except TimeoutError:
        raise TimeoutError('Checkpoint asynchronous work exceeded the remaining inference budget') from None


def databases(session):
    memory = getattr(session.workers, 'memory', None)
    return {k: v for k, v in {'memory': getattr(memory, 'db', None),
                             'profile': getattr(session.profiles, 'db', None)}.items() if v is not None}


@contextmanager
def pointer_lock(path):
    """Serialize publication/cleanup of the same logical pointer across writers."""
    with path.with_name('.' + path.name + '.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def save(session, path, progress=None):
    assert_idle(session)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pointer_lock(path):
        return save_locked(session, path, progress)


def save_locked(session, path, progress=None):
    previous = None
    if path.exists():
        try:
            pointer = json.loads(path.read_text())
            value = pointer.get('snapshot') if isinstance(pointer, dict) else None
            if isinstance(value, str) and Path(value).name == value:
                previous = value
        except (ValueError, OSError):
            pass
    owner = hashlib.sha256(path.name.encode()).hexdigest()[:24]
    name = 'snapshot-' + owner + '-' + uuid.uuid4().hex
    staging = path.parent / ('.' + name)
    staging.mkdir()
    try:
        files = {}
        for kind, connection in databases(session).items():
            target = staging / (kind + '.sqlite')
            with closing(sqlite3.connect(target)) as destination:
                connection.backup(destination)
                prune_snapshot(destination, kind, database_scope(session, kind))
            with target.open('rb') as stream:
                os.fsync(stream.fileno())
            files[kind] = {'file': target.name, 'sha256': digest(target),
                           'scope': database_scope(session, kind)}
        fields = {k: getattr(session, k) for k in FIELDS}
        fields['jobs'] = {k: {n: v for n, v in j.items() if n != 'future'} for k, j in session.jobs.items()}
        fields['memory_schedule'] = vars(session.memory_schedule)
        fields['capture_clock'] = vars(session.capture_clock)
        fields['rgb_filter_state'] = session.rgb_filter.state()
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
        write_json(path, {'format': FORMAT, 'snapshot': name, 'owner': owner,
                          'state_sha256': digest(published / 'state.json')})
        # A previously committed generation remains available during every write.
        clean_generations(path, owner, name, previous)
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
    if session.id != state['session_id']:
        raise ValueError('Restored session identity/features must match checkpoint')
    saved_settings = None
    if session.system_settings != state['system_settings']:
        # A checkpoint continues the old session with its original profile prefix.
        saved = state['system_settings']
        current = session.system_settings
        prefix = 'Session settings: '
        if any(message.get('role') != 'system' or not message.get('content', '').startswith(prefix)
               for message in (saved, current)):
            raise ValueError('Restored session identity/features must match checkpoint')
        saved_settings = json.loads(saved['content'][len(prefix):])
        current_settings = json.loads(current['content'][len(prefix):])
        if ({k: v for k, v in saved_settings.items() if k != 'consolidated_profile'}
                != {k: v for k, v in current_settings.items() if k != 'consolidated_profile'}):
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
    schedule, clock, asr = (fields.pop(k) for k in ('memory_schedule', 'capture_clock', 'transcription'))
    rgb_state = fields.pop('rgb_filter_state', None)
    if rgb_state is None and session.config.rgb_filter_enabled:
        raise ValueError('RGB filtering requires a checkpoint containing selector state')
    if rgb_state is not None:
        # Validate before applying either database restore plan.
        from .rgb_filter import RGBFrameFilter
        restored_filter = RGBFrameFilter(session.rgb_filter.config)
        restored_filter.restore(rgb_state)
    if bool(asr is not None) != bool(session.transcription):
        raise ValueError('Resume requires the same ASR setting')
    plans = []
    for kind, entry in state['databases'].items():
        with closing(sqlite3.connect('file:' + str(folder / entry['file']) + '?mode=ro', uri=True)) as source:
            plans.append(prepare_restore(source, destinations[kind], kind,
                                         database_scope(session, kind), entry))
    restore_databases(plans)
    for key, value in fields.items():
        setattr(session, key, value)
    if saved_settings is not None:
        session.system_settings = state['system_settings']
        session.model_settings = saved_settings
    session.memory_schedule.__dict__.update(schedule)
    session.capture_clock.__dict__.update(clock)
    if rgb_state is not None:
        session.rgb_filter = restored_filter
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

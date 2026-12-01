"""A checkpoint owns one session's journal, not the shared live store."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest import mock

from streaming_agent.agent_context import AgentConfig
from streaming_agent.checkpoints import load, save
from streaming_agent.profile_memory import ProfileMemory
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, Workers as FakeWorkers


class CheckpointIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.sessions, self.workers, self.profiles = [], [], []
        self.config = AgentConfig(profile_memory_enabled=False, hierarchical_memory_enabled=True,
                                  structured_handoff_enabled=True, observation_interval=0)

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        for workers in self.workers:
            await workers.close()
        for profile in self.profiles:
            profile.close()
        self.temp.cleanup()

    def store(self):
        workers = Workers({'runtime':vars(self.config)}, self.root/f'memory-{len(self.workers)}')
        self.workers.append(workers)
        return workers

    def session(self, ident, workers, *, profile=None):
        config = self.config if isinstance(workers, Workers) else AgentConfig(
            visual_memory_enabled=False, profile_memory_enabled=profile is not None, observation_interval=0)
        session = Session(ident, Model(), workers, self.root/f'trace-{len(self.sessions)}', config,
                          profiles=profile)
        self.sessions.append(session)
        return session

    def patch(self, workers, ident, timestamp, label):
        frames = [scene(timestamp)]
        workers.memory.commit_activity_patches(ident, [{'id':'activity', 'activity':label}],
            frames, frames, timestamp, f'{ident}-{timestamp}')

    def memory_rows(self, workers, ident):
        return {'labels':[tuple(row) for row in workers.memory.db.execute(
            'SELECT * FROM am_labels WHERE session=? ORDER BY seq', (ident,))],
            'frames':[tuple(row) for row in workers.memory.db.execute(
            'SELECT * FROM am_frames WHERE session=? ORDER BY ts', (ident,))]}

    def profile(self, directory, ident):
        profile = ProfileMemory(directory, ident)
        self.profiles.append(profile)
        return profile

    def preference(self, profile, sid, value=None):
        change = {'op':'forget' if value is None else 'remember', 'key':'drink',
                  'source_input_id':'u1', 'source_quote':'My preference'}
        if value is not None:
            change.update(value=value, category='preference')
        profile.apply([change], {'u1':{'id':'u1', 'text':'My preference', 'video_time':0}}, sid)

    async def test_shared_memory_restores_only_the_requested_session(self):
        workers = self.store()
        a = self.session('A', workers)
        self.patch(workers, 'A', 0, 'I cook')
        self.patch(workers, 'B', 0, 'I wash a cup')
        pointer = self.root/'checkpoints/a.json'
        await a.save_checkpoint(pointer)
        folder, state = load(pointer)
        self.assertEqual(state['databases']['memory']['scope'], {'column':'session', 'value':'A'})
        with sqlite3.connect(folder/'memory.sqlite') as snapshot:
            self.assertEqual(snapshot.execute('SELECT DISTINCT session FROM am_frames').fetchall(), [('A',)])
        self.patch(workers, 'A', 1, 'I prepare coffee')
        self.patch(workers, 'B', 1, 'I prepare tea')
        before_b = self.memory_rows(workers, 'B')
        with workers.memory.db:
            workers.memory.db.execute('INSERT INTO am_vectors VALUES(?,?)', ('later-shared-cache', '[1]'))
        restored = self.session('A', workers)
        restored.restore_checkpoint(pointer)
        self.assertEqual(self.memory_rows(workers, 'B'), before_b)
        self.assertEqual(workers.memory.recording_state('A', 1)['activity']['label'], 'I cook')
        self.assertEqual(len(self.memory_rows(workers, 'A')['frames']), 1)
        self.assertEqual(workers.memory.db.execute('SELECT vector FROM am_vectors WHERE key=?',
            ('later-shared-cache',)).fetchone()[0], '[1]')

    async def test_fresh_store_rebases_conflicting_global_sequence_ids(self):
        source = self.store()
        a = self.session('A', source)
        self.patch(source, 'A', 0, 'I cook')
        self.patch(source, 'A', 1, 'I prepare coffee')
        pointer = self.root/'checkpoints/a.json'
        await a.save_checkpoint(pointer)
        target = self.store()
        self.patch(target, 'B', 0, 'I wash a cup')
        self.patch(target, 'B', 1, 'I prepare tea')
        before_b = self.memory_rows(target, 'B')
        restored = self.session('A', target)
        restored.restore_checkpoint(pointer)
        self.assertEqual(self.memory_rows(target, 'B'), before_b)
        self.assertEqual(target.memory.recording_state('A', 0)['activity']['label'], 'I cook')
        self.assertEqual(target.memory.recording_state('A', 1)['activity']['label'], 'I prepare coffee')
        self.patch(target, 'A', 2, 'I drink coffee')
        self.assertEqual(target.memory.recording_state('A', 2)['activity']['label'], 'I drink coffee')

    async def test_incompatible_shared_metadata_fails_before_any_live_rows_change(self):
        workers = self.store()
        a = self.session('A', workers)
        self.patch(workers, 'A', 0, 'I cook')
        with workers.memory.db:
            workers.memory.db.execute('INSERT INTO ego_meta VALUES(?,?)', ('embedding_signature','["old",1]'))
        pointer = self.root/'checkpoints/a.json'
        await a.save_checkpoint(pointer)
        self.patch(workers, 'A', 1, 'I prepare coffee')
        self.patch(workers, 'B', 1, 'I prepare tea')
        with workers.memory.db:
            workers.memory.db.execute('UPDATE ego_meta SET value=?', ('["new",1]',))
        before_a, before_b = self.memory_rows(workers, 'A'), self.memory_rows(workers, 'B')
        restored = self.session('A', workers)
        with self.assertRaisesRegex(ValueError, 'Shared memory store metadata differs'):
            restored.restore_checkpoint(pointer)
        self.assertEqual(self.memory_rows(workers, 'A'), before_a)
        self.assertEqual(self.memory_rows(workers, 'B'), before_b)

    async def test_named_pointers_do_not_delete_each_others_generations(self):
        a = self.session('A', FakeWorkers())
        b = self.session('B', FakeWorkers())
        first, second = self.root/'cp/a.json', self.root/'cp/b.json'
        await a.save_checkpoint(first)
        original, _ = load(first)
        for _ in range(4):
            await b.save_checkpoint(second)
        self.assertTrue(original.is_dir())
        self.assertEqual(load(first)[1]['session_id'], 'A')
        self.assertEqual(load(second)[1]['session_id'], 'B')
        self.assertEqual(len(list((self.root/'cp').glob('snapshot-*'))), 3)

    async def test_an_alias_pointer_protects_an_older_generation(self):
        a = self.session('A', FakeWorkers())
        pointer = self.root/'cp/a.json'
        await a.save_checkpoint(pointer)
        original, _ = load(pointer)
        alias = self.root/'cp/archived.pointer'
        shutil.copyfile(pointer, alias)
        for _ in range(3):
            await a.save_checkpoint(pointer)
        self.assertTrue(original.is_dir())
        self.assertEqual(load(alias)[1]['session_id'], 'A')
        alias.unlink()
        await a.save_checkpoint(pointer)
        self.assertFalse(original.exists())
        self.assertEqual(len(list((self.root/'cp').glob('snapshot-*'))), 2)

    async def test_concurrent_writers_leave_the_named_pointer_loadable(self):
        a = self.session('A', FakeWorkers())
        b = self.session('B', FakeWorkers())
        pointer = self.root/'cp/shared.json'
        with ThreadPoolExecutor(max_workers=4) as pool:
            completed = list(pool.map(lambda session: save(session, pointer), [a, b] * 8))
        self.assertEqual(len(completed), 16)
        self.assertIn(load(pointer)[1]['session_id'], {'A', 'B'})
        self.assertEqual(len(list((self.root/'cp').glob('snapshot-*'))), 2)

    async def test_cleanup_failure_does_not_fail_an_already_published_checkpoint(self):
        a = self.session('A', FakeWorkers())
        pointer = self.root/'cp/a.json'
        with mock.patch('streaming_agent.checkpoints.checkpoint_references', side_effect=OSError('busy')):
            result = await a.save_checkpoint(pointer)
        self.assertEqual(result['path'], str(pointer.resolve()))
        self.assertEqual(load(pointer)[1]['session_id'], 'A')

    async def test_live_profile_updates_and_forgets_are_not_rolled_back(self):
        profile = self.profile(self.root/'profiles', 'user')
        a = self.session('A', FakeWorkers(), profile=profile)
        self.preference(profile, 'A', 'tea')
        pointer = self.root/'cp/a.json'
        await a.save_checkpoint(pointer)
        self.preference(profile, 'B', 'coffee')
        before = profile.entries()
        restored = self.session('A', FakeWorkers(), profile=profile)
        restored.restore_checkpoint(pointer)
        self.assertEqual(profile.entries(), before)
        self.preference(profile, 'B')
        forgotten_history = profile.db.execute('SELECT * FROM memory_changes ORDER BY id').fetchall()
        restored = self.session('A', FakeWorkers(), profile=profile)
        restored.restore_checkpoint(pointer)
        self.assertEqual(profile.entries(), [])
        self.assertEqual(profile.db.execute('SELECT * FROM memory_changes ORDER BY id').fetchall(), forgotten_history)

    async def test_profile_migration_hydrates_empty_profile_without_touching_another_user(self):
        original = self.profile(self.root/'source-profiles', 'user')
        self.preference(original, 'A', 'tea')
        a = self.session('A', FakeWorkers(), profile=original)
        pointer = self.root/'cp/a.json'
        await a.save_checkpoint(pointer)
        other = self.profile(self.root/'target-profiles', 'other-user')
        self.preference(other, 'B', 'water')
        before_other = other.entries()
        target = self.profile(self.root/'target-profiles', 'user')
        restored = self.session('A', FakeWorkers(), profile=target)
        restored.restore_checkpoint(pointer)
        self.assertEqual(target.entries()[0]['value'], 'tea')
        self.assertEqual(other.entries(), before_other)

    async def test_profile_scope_mismatch_is_rejected(self):
        original = self.profile(self.root/'source-profiles', 'user')
        self.preference(original, 'A', 'tea')
        a = self.session('A', FakeWorkers(), profile=original)
        pointer = self.root/'cp/a.json'
        await a.save_checkpoint(pointer)
        different = self.profile(self.root/'target-profiles', 'different-user')
        restored = self.session('A', FakeWorkers(), profile=different)
        with self.assertRaisesRegex(ValueError, 'ownership'):
            restored.restore_checkpoint(pointer)
        self.assertEqual(different.entries(), [])

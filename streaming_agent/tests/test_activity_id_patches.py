"""Explicit activity IDs, sparse real changes and causal frame ownership."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import httpx

from streaming_agent.activity_memory import ActivityMemory
from streaming_agent.agent_context import AgentConfig
from streaming_agent.agent_protocol import ContractError, validate
from streaming_agent.foreground import ForegroundClient
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from streaming_agent.window_memory import RECORD_SCHEMA, validate_review
from streaming_agent.memory_schema import memory_ids
from .fixtures_egocentric_memory import scene
from .fixtures_react import frame
from .test_window_memory import observation


def fact(text='I fill a cup', reps=('f1',)):
    return {'text': text, 'representative_frame_ids': list(reps)}


class ActivityPatchContractTests(unittest.TestCase):
    def test_every_item_needs_id_and_a_content_field(self):
        self.assertEqual(RECORD_SCHEMA['required'], ['id'])
        for name in ['refine_activity', 'through_frame', 'end_activity']:
            self.assertNotIn(name, RECORD_SCHEMA['properties'])
        for item in [{}, {'activity': 'I cook'}, {'id': 'a1'}, {'id': 'a1', 'from_frame': 'f0'}]:
            with self.subTest(item=item), self.assertRaises(ContractError):
                validate_review({'records': [item]})
        self.assertEqual(validate_review({'records': [{'id': 'a1', 'activity': 'I cook'}]})['records'][0]['id'], 'a1')
        self.assertEqual(validate_review({'records': []}), {'records': []})
        with self.assertRaises(ContractError):
            validate({'memory': [{'id': 'a1', 'activity': 'I cook'}]}, activity_memory=True, window_memory=True)

    def test_model_chosen_activity_ids_are_recognized_as_returned_references(self):
        self.assertIn('a1', memory_ids({'entries': [{'id': 'a1', 'activity': 'I cook'}]}))
        self.assertIn('a1', memory_ids({'activity': {'id': 'a1', 'label': 'I cook'}}))
        self.assertIn('a2', memory_ids({'node': {'id': 'a2', 'kind': 'activity'}}))
        self.assertNotIn('T1', memory_ids({'tasks': [{'id': 'T1', 'text': 'Question'}]}))


class ActivityPatchStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ActivityMemory(Path(self.temp.name) / 'memory')

    async def asyncTearDown(self):
        await self.store.close()
        self.temp.cleanup()

    def commit(self, patches, start=0, end=3, op='one'):
        frames = [scene(i) for i in range(start, end + 1)]
        value = validate_review({'records': patches})['records']
        return self.store.commit_activity_patches('s', value, frames, frames, end, op)

    def entry(self, ident='a1', cutoff=3):
        graph = self.store._snapshot('s', cutoff)
        return self.store._entry(graph, graph['nodes'][ident])

    async def test_first_and_later_ids_use_the_same_empty_baseline(self):
        self.commit([{'id': 'a1', 'activity': 'I cook'},
                     {'id': 'a2', 'from_frame': 'f2', 'interactions': [fact('I read a sign', ('f2',))]}])
        self.assertEqual(self.entry('a1')['activity'], 'I cook')
        self.assertEqual(self.store.db.execute('SELECT label FROM am_activities WHERE id="a1"').fetchone()[0], 'I cook')
        self.assertEqual(self.entry('a2')['activity'], '')
        self.assertEqual(self.entry('a2')['place'], None)
        self.assertEqual(len(self.entry('a2')['interactions']), 1)
        self.assertEqual(self.entry('a2')['entities'], [])
        self.assertEqual(self.entry('a1')['time']['video'], {'start': 0, 'end': 1})
        self.assertEqual(self.entry('a2')['time']['video'], {'start': 2, 'end': 3})
        self.commit([{'id': 'a3', 'activity': 'I walk home'}], 4, 7, 'two')
        self.assertEqual(self.entry('a3', 7)['activity'], 'I walk home')
        self.assertEqual(self.store._current('s', 7), 'a3')

    async def test_description_edit_keeps_id_children_and_initial_start(self):
        self.commit([{'id': 'a1', 'activity': 'I prepare ingredients', 'place': 'kitchen',
                      'interactions': [fact()], 'entities': [{'name': 'cup', 'frame_id': 'f1'}]}])
        first = self.entry()
        self.commit([{'id': 'a1', 'activity': 'I prepare dinner'}], 4, 7, 'edit')
        latest = self.entry(cutoff=7)
        self.assertEqual(latest['id'], first['id'])
        self.assertEqual(latest['interactions'], first['interactions'])
        self.assertEqual(latest['entities'], first['entities'])
        self.assertEqual(latest['activity'], 'I prepare dinner')
        self.assertEqual(latest['time']['video'], {'start': 0, 'end': 7})
        self.assertEqual(self.entry()['activity'], 'I prepare ingredients')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0], 1)

    async def test_omitted_entries_and_fields_are_not_cleared(self):
        self.commit([{'id': 'a1', 'activity': 'I cook', 'place': 'kitchen', 'interactions': [fact()]}])
        self.commit([{'id': 'a1', 'entities': [{'name': 'cup', 'frame_id': 'f5'}], 'interactions': []}], 4, 7, 'entity')
        self.assertEqual(len(self.entry(cutoff=7)['interactions']), 1)
        before = self.entry(cutoff=7)
        self.commit([], 8, 11, 'unchanged')
        after = self.entry(cutoff=11)
        for name in ['id', 'activity', 'place', 'interactions', 'entities']:
            self.assertEqual(after[name], before[name])
        self.assertEqual(after['time']['video'], {'start': 0, 'end': 11})

    async def test_new_activity_starts_midwindow_without_repeating_old_id(self):
        self.commit([{'id': 'a1', 'activity': 'I cook'}])
        self.commit([{'id': 'a2', 'activity': 'I eat', 'from_frame': 'f6'}], 4, 7, 'new')
        self.assertEqual(self.entry('a1', 7)['time']['video'], {'start': 0, 'end': 5})
        self.assertEqual(self.entry('a2', 7)['time']['video'], {'start': 6, 'end': 7})
        self.assertTrue(self.entry('a1', 7)['closed'])
        self.assertFalse(self.entry('a2', 7)['closed'])

    async def test_historical_edit_does_not_reopen_or_move_the_activity(self):
        self.commit([{'id': 'a1', 'activity': 'I prepare food', 'place': 'kitchen'},
                     {'id': 'a2', 'activity': 'I eat', 'from_frame': 'f2'}])
        self.commit([{'id': 'a1', 'activity': 'I prepare dinner',
                      'interactions': [fact('I filled the cup', ('f1',))]}], 4, 7, 'past')
        self.assertEqual(self.store._current('s', 7), 'a2')
        self.assertEqual(self.entry('a1', 7)['time']['video'], {'start': 0, 'end': 1})
        self.assertEqual(self.entry('a2', 7)['time']['video'], {'start': 2, 'end': 7})
        self.assertEqual(self.entry('a1', 3)['activity'], 'I prepare food')
        self.assertEqual(self.entry('a1', 3)['interactions'], [])

    async def test_place_edit_is_versioned_and_does_not_allocate_an_activity(self):
        self.commit([{'id': 'a1', 'activity': 'I cook', 'place': 'room'}])
        self.commit([{'id': 'a1', 'place': 'kitchen'}], 4, 7, 'correct-place')
        self.assertEqual(self.entry(cutoff=7)['place'], 'kitchen')
        self.assertEqual(self.entry()['place'], 'room')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0], 1)

    async def test_each_patch_must_make_an_actual_change_and_failure_is_atomic(self):
        self.commit([{'id': 'a1', 'activity': 'I cook', 'interactions': [fact()],
                      'entities': [{'name': 'cup', 'frame_id': 'f1'}]}])
        noops = [{'id': 'a1', 'activity': 'I cook'}, {'id': 'a1', 'interactions': []},
                 {'id': 'a1', 'interactions': [fact()]},
                 {'id': 'a1', 'entities': [{'name': 'cup', 'frame_id': 'f1'}]},
                 {'id': 'new_empty', 'interactions': []}]
        for i, patch in enumerate(noops):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, 'no addition/change'):
                self.commit([{'id': 'a2', 'activity': 'I make dinner', 'from_frame': 'f6'}, patch], 4, 7, 'bad' + str(i))
            self.assertEqual(self.entry(cutoff=7)['activity'], 'I cook')
            self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0], 1)

    async def test_ids_do_not_collide_with_harness_allocated_children(self):
        self.commit([{'id': 'entity_1', 'activity': 'I cook',
                      'entities': [{'name': 'cup', 'frame_id': 'f1'}]}])
        self.assertEqual(self.entry('entity_1')['entities'][0]['id'], 'entity_2')
        with self.assertRaisesRegex(ValueError, 'distinct from other record IDs'):
            self.commit([{'id': 'entity_2', 'activity': 'I eat'}], 4, 7, 'collision')

    async def test_first_frame_coverage_and_evidence_ownership_are_preserved(self):
        bad = [[{'id': 'a1', 'activity': 'I cook', 'from_frame': 'f1'}],
               [{'id': 'a1', 'activity': 'I cook'}, {'id': 'a2', 'activity': 'I eat'}],
               [{'id': 'a1', 'activity': 'I cook'},
                {'id': 'a2', 'activity': 'I eat', 'from_frame': 'f2', 'interactions': [fact(reps=('f1',))]}]]
        for i, patches in enumerate(bad):
            with self.subTest(patches=patches), self.assertRaises(ValueError):
                self.commit(patches, op='bad'+str(i))
            self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0], 0)

    async def test_operation_replay_is_idempotent_and_existing_start_is_immutable(self):
        patches = [{'id': 'a1', 'activity': 'I cook'}]
        first = self.commit(patches)
        self.assertEqual(self.commit(patches), first)
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM am_activities').fetchone()[0], 1)
        with self.assertRaisesRegex(ValueError, 'existing IDs keep their timeline'):
            self.commit([{'id': 'a1', 'activity': 'I eat', 'from_frame': 'f4'}], 4, 7, 'move')
        with self.assertRaisesRegex(ValueError, 'identity reused'):
            self.commit([{'id': 'a1', 'activity': 'I eat'}])

    async def test_writer_state_contains_active_content_without_a_full_library_dump(self):
        self.assertEqual(self.store.activity_write_state('s', 0), {'active_id': None, 'activities': []})
        self.commit([{'id': 'a1', 'activity': 'I cook'},
                     {'id': 'a2', 'activity': 'I eat', 'from_frame': 'f2',
                      'interactions': [fact('I eat dinner', ('f3',))]}])
        state = self.store.activity_write_state('s', 3)
        self.assertEqual(state['active_id'], 'a2')
        self.assertEqual([e['id'] for e in state['activities']], ['a2'])
        self.assertEqual(state['activities'][0]['interactions'][0]['text'], 'I eat dinner')

    async def test_empty_descriptions_are_not_embedded_and_only_changed_text_is_reindexed(self):
        calls = []

        async def embed(content, query=False):
            calls.append(content[0]['text'])
            return [1.0, 0.0]

        self.commit([{'id': 'a1', 'interactions': [fact()]}])
        with patch.object(self.store, 'http', object()), patch.object(self.store, 'embedding', {'model': 'test'}), \
             patch.object(self.store, '_embed', side_effect=embed):
            first = await self.store.index_pending('s', 3)
            self.assertEqual(first['embedding_calls'], 1)
            self.assertEqual(calls, ['I fill a cup'])
            self.commit([{'id': 'a1', 'activity': 'I prepare a drink', 'place': 'kitchen'}], 4, 7, 'describe')
            second = await self.store.index_pending('s', 7)
            self.assertEqual(second['embedding_calls'], 2)
            calls.clear()
            self.commit([{'id': 'a1', 'activity': 'I prepare dinner'}], 8, 11, 'rename')
            third = await self.store.index_pending('s', 11)
            self.assertEqual(third['embedding_calls'], 1)
            self.assertEqual(calls, ['I prepare dinner'])


class ActivityPatchRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_wire_schema_prefix_checkpoint_and_browsing_model_chosen_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AgentConfig(input_buffer_frames=2, context_frame_budget=4,
                observation_interval=0, hierarchical_memory_enabled=True,
                structured_handoff_enabled=True, profile_memory_enabled=False)
            calls = []
            writers = []

            def respond(request):
                body = json.loads(request.content)
                calls.append(body)
                data = observation(body['messages'])
                if 'review_range' in data:
                    writers.append(data)
                    value = {'records': [{'id': 'a1', 'activity': 'I prepare dinner', 'place': 'kitchen',
                                         'interactions': [fact()]}]} if len(writers)==1 else {'records': [
                        {'id': 'a2', 'activity': 'I eat dinner', 'from_frame': 'f6'},
                        {'id': 'a1', 'activity': 'I prepare dinner and a drink'}]}
                elif data.get('user'):
                    value = {'tasks': [{'op': 'add', 'task_id': 'T1', 'mode': 'question', 'text': 'What did I prepare?'}],
                             'tools': [{'name': 'memory_browse', 'arguments': {'node_id': 'a1'}}]}
                elif any(j.get('status')=='completed' for j in data.get('jobs', [])):
                    value = {'speech': {'text': 'Dinner and a drink.', 'focus': ['T1']},
                             'tasks': [{'op': 'terminate', 'task_id': 'T1'}]}
                else:
                    value = {}
                return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(value)}, 'finish_reason': 'stop'}]})

            client = ForegroundClient({'model': 'test', 'base_url': 'http://model.invalid/v1', 'output_format': 'json_schema'})
            await client.chat.http.client.aclose()
            client.chat.http.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            resources = []
            try:
                workers = Workers({'runtime': vars(cfg)}, root/'first/memory')
                session = Session('s', client, workers, root/'first/trace', cfg)
                resources.append((session, workers))
                for start in range(0, 8, 2):
                    await session.submit(frames=[frame(start), frame(start+1)])
                    await session.wait_idle(5)
                self.assertEqual(len(writers), 2)
                self.assertEqual(writers[0]['recorded_activity'], {'active_id': None, 'activities': []})
                self.assertEqual(writers[1]['recorded_activity']['active_id'], 'a1')
                self.assertEqual(writers[1]['recorded_activity']['activities'][0]['interactions'], [fact()])
                self.assertFalse(any(e['event']=='memory_protocol_error' for e in session.trace.events))
                saved = root/'checkpoint/latest.json'
                await session.save_checkpoint(saved)
                restored_workers = Workers({'runtime': vars(cfg)}, root/'restored/memory')
                restored = Session('s', client, restored_workers, root/'restored/trace', cfg)
                resources.append((restored, restored_workers))
                restored.restore_checkpoint(saved)
                self.assertEqual(restored_workers.memory._current('s', 7), 'a2')
                await restored.submit(frame=frame(8), text='What did I prepare?')
                await restored.wait_idle(5)
                completed = [j for j in restored.jobs.values() if j['kind']=='memory_browse']
                self.assertEqual(len(completed), 1)
                self.assertEqual(completed[0]['status'], 'completed', completed)
                self.assertEqual(completed[0]['result']['node']['id'], 'a1')
                self.assertNotIn('reply_1', restored.jobs)
                await restored.submit(video_time=8)
                await restored.acknowledge('reply_1')
                self.assertEqual(restored.instructions['T1']['status'], 'completed')
                self.assertTrue(all(c['messages'][0]==calls[0]['messages'][0] for c in calls))
                for call in calls:
                    self.assertNotIn('Session settings:', call['messages'][0]['content'])
                    schema = call['response_format']['json_schema']['schema']
                    if 'review_range' in observation(call['messages']):
                        self.assertIn('id', schema['properties']['records']['items']['required'])
                    else:
                        self.assertNotIn('memory', schema['properties'])
            finally:
                for session, workers in resources:
                    await session.close()
                    await workers.close()
                await client.close()

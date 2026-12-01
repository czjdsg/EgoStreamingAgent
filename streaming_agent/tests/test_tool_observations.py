"""Model receipts keep usable evidence while raw execution records stay complete."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.agent_context import AgentConfig
from streaming_agent.memory_schema import memory_ids
from streaming_agent.observations import job_record, model_result
from streaming_agent.runtime import Session
from .fixtures_activity_overview import observation
from .fixtures_react import Model, Workers, add, frame


def retrieval():
    return {'entries': [{'id': 'activity_1', 'place': 'kitchen', 'activity': 'I make tea',
        'time': {'video': {'start': 0, 'end': 12}, 'source': 'simulated'},
        'interactions': [{'id': 'interaction_1', 'text': 'I put the cup on the shelf.',
                          'representative_frame_ids': ['f0'], 'frame_count': 1}],
        'entities': [{'id': 'entity_1', 'name': 'cup', 'frame_ids': ['f0']}],
        'score': .8, 'field_scores': {'entity': .8}, 'frame_count': 13,
        'time_owner': 'harness'}], 'total_matches': 1, 'truncated': False,
        'visibility': 'committed_windows', 'archive_cutoff': 12, 'observation_cutoff': 13,
        'score_rule': 'sum_of_field_scores', 'visual_index_source': 'disabled',
        'model_image_writes': False}


class ToolObservationTests(unittest.TestCase):
    def test_complete_entries_ids_scores_and_time_survive_without_diagnostics(self):
        raw = retrieval(); saved = copy.deepcopy(raw)
        result = model_result('memory_retrieve', raw)
        self.assertEqual(raw, saved)
        self.assertEqual(memory_ids(result), memory_ids(raw))
        entry = result['entries'][0]
        for key in ['id', 'place', 'activity', 'time', 'entities', 'score', 'field_scores']:
            self.assertEqual(entry[key], raw['entries'][0][key])
        self.assertEqual(entry['interactions'][0]['representative_frame_ids'], ['f0'])
        self.assertNotIn('frame_count', entry)
        self.assertNotIn('time_owner', entry)
        self.assertNotIn('archive_cutoff', result)
        self.assertEqual(result['total_matches'], 1)
        self.assertFalse(result['truncated'])

    def test_image_admission_and_missing_evidence_are_never_hidden(self):
        raw = {'frames': [frame(0).to_dict()], 'returned_frame_ids': ['f0'],
            'already_visible_frame_ids': ['f1'], 'deferred_frame_ids': ['f2'],
            'not_archived_frame_ids': ['f3'], 'deferred_image_ids': ['f4'],
            'images_truncated': True, 'selection': 'near_representatives',
            'remaining_frame_count': 20, 'visibility': 'committed_windows'}
        result = model_result('memory_expand', raw)
        for key in raw.keys() - {'frames', 'visibility'}:
            self.assertEqual(result[key], raw[key])
        self.assertEqual(result['frames'], [{'id': 'f0', 'video_time': 0.0}])
        self.assertIn('image', raw['frames'][0])
        empty = model_result('memory_retrieve', {'entries': [], 'coverage': 'no_archived_history'})
        self.assertEqual(empty['coverage'], 'no_archived_history')

    def test_browse_keeps_all_references_and_page_cursor(self):
        entry = retrieval()['entries'][0]
        raw = {'nodes': [{**entry, 'children': ['interaction_1'], 'entity_ids': ['entity_1']}],
               'total': 2, 'offset': 0, 'next_offset': 1}
        result = model_result('memory_browse', raw)
        self.assertEqual(memory_ids(result), memory_ids(raw))
        self.assertEqual(result['next_offset'], 1)
        self.assertNotIn('children', result['nodes'][0])
        self.assertNotIn('entity_ids', result['nodes'][0])

    def test_failed_call_keeps_actionable_issues_and_deferred_actions(self):
        job = {'id': 'tool_1', 'kind': 'image_crop', 'status': 'failed', 'video_time': 1,
            'arguments': {}, 'error': 'Duplicate formatted diagnostics',
            'error_details': {'code': 'invalid_tool_arguments', 'executed': False,
                'instruction': 'Repeated general rules', 'speech_deferred': True,
                'task_termination_deferred': ['T1'],
                'issues': [{'path': 'tools.0.arguments.frame_id', 'code': 'required',
                            'message': 'Missing frame_id', 'hint': 'Use a visible original.'}]}}
        saved = copy.deepcopy(job); result = job_record(job, 6000)
        self.assertNotIn('error', result)
        self.assertNotIn('instruction', result['error_details'])
        for key in ['issues', 'speech_deferred', 'task_termination_deferred']:
            self.assertEqual(result['error_details'][key], job['error_details'][key])
        self.assertEqual(job, saved)


class ReceiptRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_observation_and_paging_use_same_compact_result(self):
        raw = retrieval()

        class EvidenceWorkers(Workers):
            async def run(self, kind, payload):
                return copy.deepcopy(raw)

        def respond(data, n):
            if n == 1:
                return {'tasks': [add()], 'tools': [
                    {'name': 'memory_retrieve', 'arguments': {'query': 'cup'}}]}
            if n == 2:
                return {'tools': [{'name': 'read_result', 'arguments': {
                    'job_id': 'tool_1', 'offset': 0, 'limit': 6000}}]}
            return {}

        with tempfile.TemporaryDirectory() as directory:
            model = Model(respond)
            session = Session('lean', model, EvidenceWorkers(), Path(directory),
                              AgentConfig(observation_interval=0, profile_memory_enabled=False))
            try:
                await session.submit(text='Question', frame=frame(0))
                self.assertTrue(await session.wait_idle())
                self.assertEqual(len(model.calls),1)
                self.assertEqual(session.jobs['tool_1']['status'],'completed')
                await session.submit(frame=frame(1))
                self.assertTrue(await session.wait_idle())
                self.assertEqual(len(model.calls),2)
                await session.submit(frame=frame(2))
                self.assertTrue(await session.wait_idle())
                self.assertEqual(len(model.calls),3)
                supplied = next(j['result'] for c in model.calls for j in observation(c).get('jobs', [])
                                if j['id'] == 'tool_1' and 'result' in j)
                expected = model_result('memory_retrieve', raw)
                self.assertEqual(supplied, expected)
                self.assertEqual(json.loads(session.jobs['tool_2']['result']['text']), expected)
                self.assertEqual(session.jobs['tool_1']['result'], raw)
                logged = next(e for e in session.trace.events
                              if e['event'] == 'worker_result' and e['job_id'] == 'tool_1')
                self.assertEqual(logged['result']['time_owner'] if 'time_owner' in logged['result']
                                 else logged['result']['entries'][0]['time_owner'], 'harness')
                self.assertEqual(session.last_decision['status'], 'ok')
            finally:
                await session.close()

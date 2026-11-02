import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.egolife import make_plan, run_case
from streaming_agent.recording_eval import timed_questions, run_recording, fingerprint
from streaming_agent.types import Frame
from .fixtures_react import Model, output, add, say, latest_data
from .fixtures_required_memory import camera
from streaming_agent.egolife_audio import TimelineAudioSource
import asyncio

def initial():
    return {'place':'kitchen','activity':'Wash cup'}


def public(ident, at, text):
    return {'id': ident, 'video_time': at, 'text': text, 'answer_format': 'mcq'}


class Source:
    loaded = []
    def __init__(self, *args):
        self.verified = set()
    def load(self, frames):
        self.loaded.extend(f['video_time'] for f in frames)
        return [Frame(f['id'], f['video_time'], camera(int(f['video_time'])).image) for f in frames]
    def close(self):
        pass


class Client(Model):
    async def close(self):
        pass


class ScriptedASR:
    model = 'SCRIPTED_ASR'
    config = {'segment_seconds': 4, 'timeout': 10, 'max_attempts': 1}

    async def transcribe(self, chunk):
        await asyncio.sleep(0)
        return {'text': f'Heard through {chunk.end_time}', 'language': 'English'}

    async def close(self):
        pass


class RecordingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        Source.loaded = []
        self.config = {'foreground': {'model': 'scripted', 'temperature': 1}, 'runtime': {
            'memory_on_rotation': False,
            'input_buffer_frames': 2, 'context_frame_budget': 4, 'observation_interval': 0,
            'hierarchical_memory_enabled': True, 'structured_handoff_enabled': True,
            'profile_memory_enabled': False}}
    def tearDown(self):
        self.temp.cleanup()

    def recording(self, questions, end=150):
        raw = make_plan([{'start_tick': 0, 'end_tick': 200, 'nframes': 200}], end, batch=2)
        return {'id': 'recording', 'benchmark': 'EgoLifeQA', 'source': {'kind': 'scripted'},
                'questions': questions, 'observations': timed_questions(raw['observations'], questions)}

    def respond(self, data, n):
        fresh = [u for u in data['user_inputs'] if not u['processed']]
        state = data.get('memory_state') or {}
        memory = [dict(id='activity_1', **initial())] if data.get('memory_update') and not state.get('active_id') else []
        if not data.get('memory_update') or 'active_id' not in state:
            memory = [initial()] if data.get('memory_update') and not state.get('activity') else []
        if fresh:
            text = fresh[-1]['text']
            letter = 'A' if text == 'first' else 'B'
            tid='task_'+fresh[-1]['id']
            return output(memory=memory, tasks=[add(tid,text=text)], speech=say(letter, complete=[tid]))
        return output(memory=memory)

    def test_fractional_and_simultaneous_questions_never_include_future_frames(self):
        q = [public('a', 1.25, 'first'), public('b', 4, 'second'), public('c', 4, 'third')]
        recording = self.recording(q)
        observations = recording['observations']
        self.assertEqual([o['question_id'] for o in observations if o['question_id']], ['a', 'b', 'c'])
        self.assertEqual([f['video_time'] for o in observations for f in o['frames']], list(range(8)))
        for o in observations:
            self.assertTrue(all(f['video_time'] <= o['video_time'] for f in o['frames']))
        self.assertEqual(next(o for o in observations if o['question_id'] == 'c')['frames'], [])

    def test_question_in_recording_gap_gets_no_synthetic_image(self):
        raw = make_plan([{'start_tick': 0, 'end_tick': 40, 'nframes': 40},
                         {'start_tick': 200, 'end_tick': 300, 'nframes': 100}], 240, batch=2)
        observations = timed_questions(raw['observations'], [public('q', 5, 'gap')])
        q = next(o for o in observations if o['question_id'])
        self.assertEqual(q['video_time'], 5)
        self.assertEqual(q['frames'], [])
        self.assertEqual([f['video_time'] for o in observations for f in o['frames']], [0, 1, 10, 11, 12])

    def test_duplicate_question_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate question'):
            self.recording([public('q', 1, 'one'), public('q', 2, 'two')])

    async def test_one_session_one_decode_and_distinct_question_receipts(self):
        recording = self.recording([public('a', 1.25, 'first'), public('b', 4.5, 'second')])
        model = Client(self.respond)
        with patch('streaming_agent.recording_eval.source_for', return_value=Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=model):
            predictions, report = await run_recording(recording, self.config, self.root/'run', minimum_free_bytes=0)
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual(Source.loaded, list(range(8)))
        self.assertEqual([p['answer'] for p in predictions], ['A', 'B'])
        self.assertEqual([p['input_id'] for p in predictions], ['u1', 'u2'])
        self.assertEqual(predictions[0]['deliveries'][0]['source_input_ids'], ['u1'])
        self.assertEqual(predictions[1]['deliveries'][0]['source_input_ids'], ['u2'])
        self.assertEqual(report['questions_answered'], 2)
        self.assertEqual(report['unmatched_deliveries'], [])
        self.assertNotIn('second', json.dumps(model.calls[0]))
        self.assertIn('first', json.dumps(model.calls[-1]))
        self.assertEqual(len([e for e in (self.root/'run/trace/events.jsonl').read_text().splitlines()
                              if json.loads(e)['event']=='session_started']), 1)

    async def test_same_time_questions_are_answered_without_replaying_frames(self):
        recording = self.recording([public('a', 3, 'first'), public('b', 3, 'second')])
        with patch('streaming_agent.recording_eval.source_for', return_value=Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=Client(self.respond)):
            predictions, report = await run_recording(recording, self.config, self.root/'same', minimum_free_bytes=0)
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual([p['answer'] for p in predictions], ['A', 'B'])
        self.assertEqual(Source.loaded, list(range(8)))

    async def test_current_question_option_labels_include_e_to_j_without_relabeling(self):
        question = public('ten', 3, 'ten options')
        question['options'] = {letter: f'original {letter}' for letter in 'ABCDEFGHIJ'}
        question['text'] += '\n' + '\n'.join(f'{k}. {v}' for k,v in question['options'].items())
        def direct(data, n):
            memory = [initial()] if data.get('memory_update') and not data['memory_state']['activity'] else []
            fresh=next((u for u in data['user_inputs'] if not u['processed']),None)
            if fresh:
                tid='task_'+fresh['id']
                return output(memory=memory,tasks=[add(tid,text=fresh['text'])],speech=say('J',complete=[tid]))
            return output(memory=memory)
        with patch('streaming_agent.recording_eval.source_for', return_value=Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=Client(direct)):
            predictions, report = await run_recording(self.recording([question]), self.config,
                self.root/'ten', minimum_free_bytes=0)
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual(predictions[0]['answer'], 'J')
        self.assertEqual(predictions[0]['status'], 'answered')
        self.assertEqual(predictions[0]['option_labels'], list('ABCDEFGHIJ'))

    async def test_question_does_not_force_an_early_window_memory_commit(self):
        model = Client(self.respond)
        config = {**self.config, 'runtime': {**self.config['runtime'], 'memory_on_rotation': True}}
        with patch('streaming_agent.recording_eval.source_for', return_value=Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=model):
            _, report = await run_recording(self.recording([public('a', 1.25, 'first')]),
                config, self.root/'window-only', minimum_free_bytes=0)
        self.assertEqual(report['status'], 'completed', report)
        review_cutoffs = [latest_data(c)['observation_cutoff'] for c in model.memory_calls
                          if latest_data(c).get('memory_update')]
        self.assertNotIn(1.25, review_cutoffs)
        self.assertEqual(review_cutoffs, [3, 7])

    async def test_nonterminal_reply_has_provenance_but_is_not_submitted(self):
        def direct(data, n):
            memory = [initial()] if data.get('memory_update') and not data['memory_state']['activity'] else []
            fresh = any(not u['processed'] for u in data['user_inputs'])
            return output(memory=memory, speech={'text': 'A' if fresh else ''})
        recording = self.recording([public('a', 1, 'first')])
        with patch('streaming_agent.recording_eval.source_for', return_value=Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=Client(direct)):
            predictions, report = await run_recording(recording, self.config, self.root/'direct', minimum_free_bytes=0)
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual(predictions[0]['answer'], '')
        self.assertEqual(predictions[0]['status'],'unanswered')
        self.assertEqual(predictions[0]['deliveries'][0]['source_input_ids'], ['u1'])

    async def test_pause_resume_keeps_earlier_answer_and_decodes_only_remaining_frames(self):
        pause = self.root/'pause.json'
        recording = self.recording([public('a', 1.25, 'first'), public('b', 6.5, 'second')])
        def pausing(data, n):
            if data['observation_cutoff'] >= 3:
                pause.write_text('{}')
            return self.respond(data, n)
        with patch('streaming_agent.recording_eval.source_for', side_effect=lambda r: Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=Client(pausing)):
            _, first_report = await run_recording(recording, self.config, self.root/'before', minimum_free_bytes=0, pause_file=pause)
        self.assertEqual(first_report['status'], 'paused', first_report)
        with patch('streaming_agent.recording_eval.source_for', side_effect=lambda r: Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=Client(self.respond)):
            predictions, report = await run_recording(recording, self.config, self.root/'after', minimum_free_bytes=0,
                resume_from=self.root/'before/checkpoints/latest.json')
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual(Source.loaded, list(range(8)))
        self.assertEqual([p['answer'] for p in predictions], ['A', 'B'])
        self.assertEqual([len(p['deliveries']) for p in predictions], [1, 1])

    async def test_asr_arrives_with_current_frames_and_resumes_its_source_cursor(self):
        pause = self.root/'audio-pause.json'
        recording = self.recording([public('a', 1.25, 'first'), public('b', 6.5, 'second')])
        config = {**self.config, 'transcription': {'model': 'SCRIPTED_ASR', 'base_url': 'http://unused'}}
        sources = []
        def audio_reader(*args):
            reader = TimelineAudioSource([{'start_tick': 0, 'end_tick': 200}], 0, chunk_seconds=2)
            reader._decode = lambda index: (0, b'\x01\x00' * 160000)
            sources.append(reader)
            return reader
        def pausing(data, n):
            if data['observation_cutoff'] >= 3:
                pause.write_text('{}')
            return self.respond(data, n)
        first = Client(pausing)
        with patch('streaming_agent.recording_eval.source_for', side_effect=lambda r: Source()), \
             patch('streaming_agent.recording_eval.audio_source_for', side_effect=audio_reader), \
             patch('streaming_agent.workers.ASRClient', return_value=ScriptedASR()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=first):
            _, report = await run_recording(recording, config, self.root/'audio-before', minimum_free_bytes=0, pause_file=pause)
        self.assertEqual(report['status'], 'paused', report)
        first_cutoff = recording['observations'][0]['video_time']
        self.assertEqual(latest_data(first.calls[0])['observation_cutoff'], first_cutoff)
        self.assertEqual(latest_data(first.calls[0])['audio_evidence'][-1]['end_time'], first_cutoff)
        self.assertTrue(any(latest_data(c)['observation_cutoff'] == 1.25 and
                            latest_data(c)['audio_evidence'][-1]['end_time'] == 1.25 for c in first.calls))
        second = Client(self.respond)
        with patch('streaming_agent.recording_eval.source_for', side_effect=lambda r: Source()), \
             patch('streaming_agent.recording_eval.audio_source_for', side_effect=audio_reader), \
             patch('streaming_agent.workers.ASRClient', return_value=ScriptedASR()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=second):
            predictions, report = await run_recording(recording, config, self.root/'audio-after', minimum_free_bytes=0,
                resume_from=self.root/'audio-before/checkpoints/latest.json')
        self.assertEqual(report['status'], 'completed', report)
        self.assertTrue(report['audio_enabled'])
        self.assertEqual([p['answer'] for p in predictions], ['A', 'B'])
        self.assertEqual(Source.loaded, list(range(8)))
        received = []
        for folder in ['audio-before', 'audio-after']:
            for line in (self.root/folder/'trace/events.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row['event'] == 'asr_audio_received':
                    received.append(row['audio'])
        self.assertEqual(received[0]['start_time'], 0)
        self.assertEqual(received[-1]['end_time'], 7)
        self.assertTrue(all(a['end_time'] == b['start_time'] for a, b in zip(received, received[1:])))
        self.assertEqual(len(received), report['audio_chunks'])
        for messages in first.calls + second.calls:
            call = latest_data(messages)
            self.assertTrue(all(e['end_time'] <= call['observation_cutoff'] for e in call['audio_evidence']))

    async def test_legacy_passive_checkpoint_import_does_not_restart_prefix(self):
        pause = self.root/'legacy-pause.json'
        clips = [{'start_tick': 0, 'end_tick': 200, 'nframes': 200}]
        legacy_plan = make_plan(clips, 150, batch=2)
        old_question = {'id':'old','query_time':{'date':'DAY1','time':'00000710'},
                        'question':'legacy','options':dict(zip('ABCD',('a','b','c','d')))}
        def seed(data, n):
            pause.write_text('{}')
            return output(memory=[initial()])
        with patch('streaming_agent.egolife.TimelineSource', Source), \
             patch('streaming_agent.egolife.ForegroundClient', return_value=Client(seed)):
            _, first_report = await run_case(old_question, clips, legacy_plan, self.config, self.root/'legacy', minimum_free_bytes=0, pause_file=pause)
        self.assertEqual(first_report['status'], 'paused', first_report)
        recording = self.recording([public('a', 3.25, 'first'), public('b', 6.5, 'second')])
        prefix = [f for o in recording['observations'] for f in o['frames']][:2]
        recording['seed'] = {'prefix_frames': 2, 'legacy_plan_sha256': hashlib.sha256(json.dumps(legacy_plan,sort_keys=True).encode()).hexdigest(),
                             'source_prefix_sha256': fingerprint(prefix)}
        with patch('streaming_agent.recording_eval.source_for', side_effect=lambda r: Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient', return_value=Client(self.respond)):
            predictions, report = await run_recording(recording, self.config, self.root/'continued', minimum_free_bytes=0,
                resume_from=self.root/'legacy/checkpoints/latest.json')
        self.assertEqual(report['status'], 'completed', report)
        self.assertEqual(report['inherited_frames'], 2)
        self.assertEqual(Source.loaded, list(range(8)))
        self.assertEqual([p['answer'] for p in predictions], ['A','B'])

    async def test_append_only_plan_extension_preserves_answers_and_consumed_frames(self):
        questions = [public('a',1.25,'first'),public('b',6.5,'second')]
        full = self.recording(questions)
        full.update(allow_plan_extension=True, plan_complete=True)
        full['source']['clips'] = [{'sha256':'pinned-source'}]
        raw = make_plan([{'start_tick':0,'end_tick':200,'nframes':200}],70,batch=2)
        partial = {**full, 'observations':timed_questions(raw['observations'],questions[:1]),'plan_complete':False}
        with patch('streaming_agent.recording_eval.source_for',side_effect=lambda r:Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient',return_value=Client(self.respond)):
            _, first_report = await run_recording(partial,self.config,self.root/'partial',minimum_free_bytes=0)
        self.assertEqual(first_report['status'],'awaiting_plan_extension',first_report)
        self.assertEqual(Source.loaded,[0,1,2,3])
        with patch('streaming_agent.recording_eval.source_for',side_effect=lambda r:Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient',return_value=Client(self.respond)):
            predictions, report = await run_recording(full,self.config,self.root/'extended',minimum_free_bytes=0,
                resume_from=self.root/'partial/checkpoints/latest.json')
        self.assertEqual(report['status'],'completed',report)
        self.assertEqual(Source.loaded,list(range(8)))
        self.assertEqual([p['answer'] for p in predictions],['A','B'])
        events=[json.loads(line) for line in (self.root/'extended/trace/events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(e['event']=='recording_plan_extended' for e in events),1)

    async def test_plan_extension_rejects_changed_past_input(self):
        import copy
        questions=[public('a',1.25,'first'),public('b',6.5,'second')]
        full=self.recording(questions);full.update(allow_plan_extension=True,plan_complete=True)
        full['source']['clips']=[{'sha256':'pinned-source'}]
        raw=make_plan([{'start_tick':0,'end_tick':200,'nframes':200}],70,batch=2)
        partial={**full,'observations':timed_questions(raw['observations'],questions[:1]),'plan_complete':False}
        with patch('streaming_agent.recording_eval.source_for',side_effect=lambda r:Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient',return_value=Client(self.respond)):
            await run_recording(partial,self.config,self.root/'old-plan',minimum_free_bytes=0)
        changed=copy.deepcopy(full);changed['observations'][0]['frames'][0]['video_time']=.5
        with patch('streaming_agent.recording_eval.source_for',side_effect=lambda r:Source()), \
             patch('streaming_agent.recording_eval.ForegroundClient',return_value=Client(self.respond)):
            _, report=await run_recording(changed,self.config,self.root/'bad-extension',minimum_free_bytes=0,
                resume_from=self.root/'old-plan/checkpoints/latest.json')
        self.assertEqual(report['status'],'failed')
        self.assertIn('already consumed',report['error'])
        self.assertEqual(Source.loaded,[0,1,2,3])


if __name__ == '__main__':
    unittest.main()

import base64
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from streaming_agent.ipibench import observation_plan,user_text,run_item,TASK_INSTRUCTIONS
from streaming_agent.ipibench_scoring import official_result,evaluate_task,NO_ANSWER
from streaming_agent.foreground import ForegroundClient
from .fixtures_egocentric_memory import scene

REPO = Path(os.environ.get('IPIBENCH_ROOT', 'data/IPI'))


def wrap(task,ann,group='Proactive_Monitoring'):
    return {'id':task+'-'+str(ann['id']),'official_id':str(ann['id']),'group':group,'task':task,'annotation':copy.deepcopy(ann)}


def perfect(item):
    ann=item['annotation'];task=item['task'];events=[]
    mapping={str(i):f'u{i+1}' for i in range(len(ann['question']))}
    proactive=ann['answer'][:1] if task=='Task_Cancellation' else [a for a in ann['answer'] if a.get('type','proactive')!='reactive']
    for answer in proactive:
        events.append({'time':answer['trigger_time'],'text':answer.get('text','event'),
            'proactive':True,'reactive_final':False,'source_input_ids':['u1'],'task_ids':['W1']})
    for i,q in enumerate(ann['question']):
        if q.get('type')!='reactive':continue
        answer=next(a for a in ann['answer'] if a.get('type')=='reactive' and a['trigger_time']==q['t'])
        events.append({'time':q['t'],'text':answer['text_list'][0],'proactive':False,'reactive_final':True,
            'source_input_ids':[mapping[str(i)]],'task_ids':['Q'+str(i)]})
    events.sort(key=lambda e:e['time'])
    return {'events':events,'question_input_ids':mapping}


class InputPlanTests(unittest.TestCase):
    def sample(self):
        return {'video_st':10,'video_ed':15,'question':[{'t':10,'text':'Notify me when the event happens; output <attention>, otherwise output <silence>.'},
            {'t':12.5,'text':'What is the color?'}],'answer':[{'trigger_time':14,'text':'secret'}]}

    def test_full_grid_and_inserted_questions_have_no_future_frame(self):
        plan=observation_plan(self.sample())
        self.assertEqual([p['frame_time'] for p in plan if p['frame_time'] is not None],list(range(10,16)))
        question=next(p for p in plan if p['question_index']==1)
        self.assertEqual(question['source_time'],12.5);self.assertIsNone(question['frame_time'])
        self.assertFalse(any(p['frame_time'] is not None and p['frame_time']>12.5 for p in plan[:plan.index(question)+1]))

    def test_trigger_and_reference_answers_cannot_change_observations(self):
        sample=self.sample();before=observation_plan(sample)
        sample['answer']=[{'trigger_time':100000,'text':'another secret'}]
        self.assertEqual(observation_plan(sample),before)
        self.assertNotIn('secret',json.dumps(before));self.assertNotIn('<attention>',json.dumps(before))

    def test_same_time_questions_do_not_duplicate_a_frame(self):
        sample=self.sample();sample['question'][1]['t']=10
        plan=observation_plan(sample)
        self.assertEqual(plan[0]['frame_time'],10);self.assertIsNone(plan[1]['frame_time'])
        self.assertEqual([p['question_index'] for p in plan[:2]],[0,1])

    def test_notification_format_translation_preserves_requested_attribute(self):
        value=user_text('Count how many pillows; output <attention> followed by a number, otherwise output <silence>.')
        self.assertIn('reply with a number',value);self.assertIn('remain silent',value)
        self.assertNotIn('<',value)


@unittest.skipUnless((REPO/'Benchmark').is_dir() and (REPO/'Evaluate').is_dir(), 'Set IPIBENCH_ROOT for optional released benchmark/scorer integration tests')
class ReleasedScorerTests(unittest.TestCase):
    def test_all_nine_tasks_score_perfect_delivered_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path in sorted((REPO/'Benchmark').rglob('*.json')):
                rows=json.loads(path.read_text());task=path.stem;group=path.parent.name
                if task in ['Proactive_Timing','Proactive_Understanding']:
                    representatives={}
                    for row in rows:representatives.setdefault(row['task'].rsplit('/',1)[-1],row)
                    rows=list(representatives.values())
                else:rows=rows[:1]
                items=[wrap(task,row,group) for row in rows]
                with self.subTest(task=task):
                    result=evaluate_task(items,{i['id']:perfect(i) for i in items},REPO/'Evaluate',Path(temporary)/task)
                    self.assertAlmostEqual(result['score'],100.)

    def test_cancel_after_user_instruction_is_not_accepted(self):
        ann=json.loads((REPO/'Benchmark/Proactive_Task_Management/Task_Cancellation.json').read_text())[0]
        item=wrap('Task_Cancellation',ann,'Proactive_Task_Management');prediction=perfect(item)
        prediction['events'].append({'time':ann['answer'][1]['trigger_time'],'text':'event','proactive':True})
        with tempfile.TemporaryDirectory() as temporary:
            result=evaluate_task([item],{item['id']:prediction},REPO/'Evaluate',temporary)
        self.assertEqual(result['score'],0.)

    def test_repeated_notifications_require_the_correct_number_of_occurrences(self):
        ann=json.loads((REPO/'Benchmark/Proactive_Monitoring/Repeated_Proactiveness.json').read_text())[0]
        item=wrap('Repeated_Proactiveness',ann);prediction=perfect(item)
        prediction['events'].append({'time':60,'text':'duplicate','proactive':True})
        with tempfile.TemporaryDirectory() as temporary:
            result=evaluate_task([item],{item['id']:prediction},REPO/'Evaluate',temporary)
        self.assertEqual(result['score'],0.)

    def test_absent_reactive_reply_does_not_match_every_reference_as_empty_string(self):
        for task in ['Reactive_to_Proactive','Reactive_after_Proactive']:
            ann=json.loads((REPO/'Benchmark/Interleaved_Reactive_Proactive'/(task+'.json')).read_text())[0]
            item=wrap(task,ann,'Interleaved_Reactive_Proactive');prediction=perfect(item)
            prediction['events']=[e for e in prediction['events'] if e['proactive']]
            with tempfile.TemporaryDirectory() as temporary:
                result=evaluate_task([item],{item['id']:prediction},REPO/'Evaluate',temporary)
            self.assertEqual(result['score'],0.)
            self.assertIn(NO_ANSWER,official_result(item,prediction)['result'])

    def test_prediction_selection_does_not_use_gold_trigger_times(self):
        ann=json.loads((REPO/'Benchmark/Proactive_Monitoring/Proactive_Timing.json').read_text())[0]
        item=wrap('Proactive_Timing',ann);prediction={'events':[{'time':ann['video_st']+1,'text':'early','proactive':True}]}
        first=official_result(item,prediction)
        item['annotation']['answer'][0]['trigger_time']+=100
        second=official_result(item,prediction)
        self.assertEqual(first['result_time'],second['result_time'])
        self.assertEqual(first['result_text'],second['result_text'])

    def test_missing_reactive_answer_does_not_accidentally_contain_the_word_no(self):
        ann=json.loads((REPO/'Benchmark/Interleaved_Reactive_Proactive/Reactive_after_Proactive.json').read_text())[0]
        ann['answer'][1]['text_list']=['no']
        item=wrap('Reactive_after_Proactive',ann,'Interleaved_Reactive_Proactive');prediction=perfect(item)
        prediction['events']=[e for e in prediction['events'] if e['proactive']]
        with tempfile.TemporaryDirectory() as temporary:
            result=evaluate_task([item],{item['id']:prediction},REPO/'Evaluate',temporary)
        self.assertEqual(result['score'],0.)

    def test_missing_trigger_cannot_match_a_zero_timestamp_target(self):
        ann=json.loads((REPO/'Benchmark/Proactive_Monitoring/Proactive_Timing.json').read_text())[0]
        ann['answer'][0]['trigger_time']=0;item=wrap('Proactive_Timing',ann)
        with tempfile.TemporaryDirectory() as temporary:
            result=evaluate_task([item],{item['id']:{'events':[]}},REPO/'Evaluate',temporary)
        self.assertEqual(result['score'],0.)


class RuntimeAndResumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_inserted_question_preserves_watch_and_checkpoint_does_not_replay_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);images=root/'images';images.mkdir()
            for t in range(6):(images/(str(t)+'.png')).write_bytes(base64.b64decode(scene(t)['image'].split(',')[1]))
            item={'id':'fixture','task':'Reactive_under_Proactive','group':'Interleaved_Reactive_Proactive','image_directory':str(images),
                'annotation':{'id':1,'video_st':0,'video_ed':5,'question':[
                    {'t':0,'text':'Remind me when the event happens.','type':'proactive'},
                    {'t':2,'text':'What color is it?','type':'reactive'}],
                    'answer':[{'trigger_time':3},{'trigger_time':2,'type':'reactive','text_list':['red']}]}}
            calls=[]
            def handler(request):
                body=json.loads(request.content)
                data=json.loads(next(m for m in reversed(body['messages']) if m['role']=='user')['content'][0]['text'])
                calls.append(copy.deepcopy(data))
                text=json.dumps(data.get('user',[]))
                if 'What color' in text:
                    output={'speech':'red','tasks':[{'op':'add','task_id':'Q1','text':'What color is it?','mode':'question'},
                        {'op':'terminate','task_id':'Q1'}]}
                elif data.get('user'):
                    output={'tasks':[{'op':'add','task_id':'W1','text':'Remind me when the event happens.','mode':'watch_once'}]}
                elif data['time']==3:output={'speech':'The event is happening.','tasks':[{'op':'terminate','task_id':'W1'}]}
                else:output={}
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(output)},'finish_reason':'stop'}]})
            clients=[]
            for _ in range(2):
                client=ForegroundClient({'base_url':'http://model.invalid/v1','model':'test','output_format':'json_schema'})
                await client.chat.http.client.aclose();client.chat.http.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
                clients.append(client)
            def factory(cfg):
                client=clients.pop(0);client.task_instructions=TASK_INSTRUCTIONS;return client
            settings={'foreground':{'base_url':'http://model.invalid/v1','model':'test'},'embedding':None,'background':None,
                'runtime':{'input_buffer_frames':1,'context_frame_budget':128,'observation_interval':0,
                    'visual_memory_enabled':True,'hierarchical_memory_enabled':True,'structured_handoff_enabled':True,
                    'profile_memory_enabled':False}}
            with patch('streaming_agent.ipibench.ForegroundClient',side_effect=factory):
                prediction,report=await run_item(item,settings,root/'one',max_observations=3)
                self.assertEqual(report['status'],'preflight_partial',report)
                prefix=len(calls)
                prediction,report=await run_item(item,settings,root/'two',resume_from=root/'one/checkpoints/latest.json')
            self.assertEqual(report['status'],'completed',report)
            self.assertEqual(report['frames_seen'],6)
            self.assertFalse(any(c.get('user') for c in calls[prefix:]))
            result=official_result(item,prediction)
            self.assertEqual(result['result'],[3.,'red'])
            self.assertEqual(sum(e['reactive_final'] for e in prediction['events']),1)
            self.assertEqual(sum(e['proactive'] for e in prediction['events']),1)

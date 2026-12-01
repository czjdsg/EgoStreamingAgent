import copy
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..estp import sample_boundary, observations, drain, run_sample
from ..estp_scoring import load_official, evaluate_case, aggregate
from .fixtures_react import Model, Workers, frame, output


def sample():
    return {'clip_start_time': .5, 'clip_end_time': 30.5, 'question': 'Watch the cup.', 'question_time': 2.25,
            'conversation': [{'role': 'assistant', 'content': 'SECRET_GOLD', 'start_time': 5, 'end_time': 6},
                             {'role': 'assistant', 'content': 'SECRET_OTHER', 'start_time': 28, 'end_time': 29}]}


class ESTPPlanTests(unittest.TestCase):
    def test_official_single_bounds(self):
        item = sample_boundary('sq', sample())
        self.assertEqual((item['start'], item['end']), (.5, 29))
        self.assertEqual(item['questions'], [{'time': 2.25, 'text': 'Watch the cup.'}])

    def test_goalstep_field_alias(self):
        qa = sample();qa['start_time']=qa.pop('clip_start_time');qa['end_time']=qa.pop('clip_end_time')
        self.assertEqual(sample_boundary('sq', qa), sample_boundary('sq', sample()))

    def test_contextual_uses_native_fbf_last_end(self):
        qa=sample();qa.pop('question');qa['clip_end_time']=20
        qa['conversation'] += [{'role':'user','content':'later','time':9.25},{'role':'user','content':'first','time':1.25}]
        item=sample_boundary('cq', qa)
        self.assertEqual(item['end'],29)
        self.assertEqual([q['text'] for q in item['questions']],['first','later'])

    def test_questions_flush_without_future_frames(self):
        item=sample_boundary('sq',sample());p=observations(item,batch=16,source_fps=2,nframes=100)
        q=next(o for o in p if o['text'])
        self.assertEqual(q['time'],2.25)
        self.assertTrue(all(f['time']<=q['time'] and f['source_time']<=q['time'] for f in q['frames']))
        self.assertTrue(all(o['text'] is None for o in p if o['time']<2.25))

    def test_one_frame_per_observation_and_fixed_grid(self):
        p=observations(sample_boundary('sq',sample()),batch=1,source_fps=2,nframes=100)
        self.assertTrue(all(len(o['frames'])<=1 for o in p))
        frames=[f for o in p for f in o['frames']]
        self.assertEqual([f['time'] for f in frames],[.5+i for i in range(29)])
        self.assertEqual(len(frames),len({f['index'] for f in frames}))

    def test_fractional_question_does_not_delay_an_already_arrived_frame(self):
        p=observations(sample_boundary('sq',sample()),batch=1,source_fps=2,nframes=100)
        prior=next(o for o in p if o['frames'] and o['frames'][0]['time']==1.5)
        self.assertEqual(prior['time'],1.5);self.assertIsNone(prior['text'])
        query=next(o for o in p if o['text'])
        self.assertEqual(query['time'],2.25);self.assertEqual(query['frames'],[])

    def test_no_gold_answer_or_internal_answer_windows_in_plan(self):
        qa=sample();a=observations(sample_boundary('sq',qa))
        qa['conversation'][0].update(content='DIFFERENT_GOLD',start_time=10,end_time=11)
        b=observations(sample_boundary('sq',qa))
        self.assertEqual(a,b)
        self.assertNotIn('SECRET',str(a))

    def test_zero_duration_official_sample_keeps_one_observation(self):
        qa=sample();qa['question_time']=.5;qa['conversation']=[{'role':'assistant','content':'x','start_time':.5,'end_time':.5}]
        p=observations(sample_boundary('sq',qa),source_fps=2,nframes=100)
        self.assertEqual(len(p),1);self.assertEqual(len(p[0]['frames']),1);self.assertEqual(p[0]['time'],.5)

    def test_fractional_start_floor_is_causal(self):
        item={'start':1.24,'end':4.24,'questions':[{'time':1.24,'text':'q'}]}
        frames=[f for o in observations(item,source_fps=2,nframes=20) for f in o['frames']]
        self.assertEqual([f['index'] for f in frames],[2,4,6,8])
        self.assertTrue(all(f['source_time']<=f['time'] for f in frames))

    def test_video_end_does_not_make_nonexistent_frame(self):
        item={'start':0,'end':2,'questions':[{'time':0,'text':'q'}]}
        p=observations(item,source_fps=2,nframes=4)
        self.assertTrue(all(f['index']<4 for o in p for f in o['frames']))


class ESTPReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_reply_time_comes_from_execution_not_answer_text(self):
        class Fake:
            class config:
                max_result_turns=4
            last_decision={'status':'ok'}
            jobs={'r':{'id':'r','kind':'answer','status':'ready','reply_kind':'final','video_time':9.5,'result':{'text':'I saw it at 2 seconds.'}}}
            waits=[]
            async def wait_idle(self,timeout,*,include_tools=True):
                self.waits.append(include_tools)
                return True
            async def acknowledge(self,id):self.jobs[id]['status']='delivered'
        session=Fake()
        result=await drain(session,10)
        self.assertEqual(result[0]['time'],9.5)
        self.assertEqual(session.waits,[False,False])

    async def test_ready_delivery_is_persisted_before_foreground_error(self):
        class Fake:
            class config:
                max_result_turns=4
            last_decision={'status':'error','error':'tail failed','error_code':'foreground_error'}
            jobs={'r':{'id':'r','kind':'answer','status':'ready','video_time':9.5,'result':{'text':'Final view'}}}
            async def wait_idle(self,timeout,*,include_tools=True):return True
            async def acknowledge(self,id):self.jobs[id]['status']='delivered'
        delivered=[]
        async def persist(reply):delivered.append(reply)
        with self.assertRaisesRegex(RuntimeError,'tail failed'):
            await drain(Fake(),None,on_delivery=persist)
        self.assertEqual([r['content'] for r in delivered],['Final view'])


class ESTPToolTailTests(unittest.IsolatedAsyncioTestCase):
    async def run_tail(self,root,*,max_observations=None,failure=False):
        class Reader:
            fps=1.0
            nframes=3
            def __init__(self,path):pass
            def load(self,steps):return [frame(step['index']) for step in steps]
            def close(self):pass
        class OfflineModel(Model):
            async def close(self):pass
        class OfflineWorkers(Workers):
            async def close(self):pass
            async def run(self,kind,payload):
                await asyncio.sleep(.01)
                return await super().run(kind,payload)
        def respond(data,n):
            if n==1:
                return output(tasks=[{'op':'add','task_id':'G','text':'Watch','mode':'guidance'}])
            if n in {3,4}:
                return output(speech='Intermediate' if n==4 else '',focus=['G'] if n==4 else [],
                    tools=[{'name':'delegate','arguments':{'instruction':'Inspect final view'}}])
            if n==5:
                return {'speech':{'text':123,'focus':['G']}} if failure else output(speech='Final answer',focus=['G'])
            return output()
        model=OfflineModel(respond);workers=OfflineWorkers()
        item={'id':'tail','key':'sq|v|c|0','subset':'sq','video_path':'unused.mp4',
              'start':0.,'end':2.,'questions':[{'time':0.,'text':'Watch'}],
              'boundary_policy':'official_native_frame_by_frame'}
        settings={'foreground':{'model':'scripted'},'sampling':{'fps':1},'runtime':{
            'input_buffer_frames':1,'context_frame_budget':3,'observation_interval':0,
            'visual_memory_enabled':False,'profile_memory_enabled':False,
            'skip_invalid_turns':False,'max_attempts':1,
            'model_timeout':None,'worker_timeout':None}}
        with patch('streaming_agent.estp.SequentialVideo',Reader), \
             patch('streaming_agent.estp.ForegroundClient',return_value=model), \
             patch('streaming_agent.estp.Workers',return_value=workers):
            prediction,report=await run_sample(item,settings,root,timeout=None,max_observations=max_observations)
        self.assertEqual(json.loads((root/'prediction.json').read_text()),prediction)
        return prediction,report,model,workers

    async def test_tail_replies_use_last_video_time_and_add_no_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            prediction,report,model,workers=await self.run_tail(Path(directory))
            self.assertEqual(report['status'],'completed',report)
            self.assertEqual([(r['content'],r['time']) for r in prediction['utterances']],
                             [('Intermediate',2.),('Final answer',2.)])
            self.assertEqual(report['tool_tail']['rounds'],2)
            self.assertEqual(len(report['observations']),3)
            self.assertEqual(len(model.calls),5)
            self.assertEqual(model.memory_calls,[])
            self.assertEqual(len(workers.calls),2)
            self.assertIsNone(report['sample_budget_seconds'])

    async def test_partial_preflight_does_not_mark_or_drain_the_stream_end(self):
        with tempfile.TemporaryDirectory() as directory:
            prediction,report,model,workers=await self.run_tail(Path(directory),max_observations=2)
            self.assertEqual(report['status'],'preflight_partial',report)
            self.assertNotIn('tool_tail',report)
            self.assertEqual(len(report['observations']),2)
            self.assertEqual(len(model.calls),2)
            self.assertEqual(prediction['utterances'],[])
            self.assertEqual(workers.calls,[])

    async def test_tail_error_preserves_already_delivered_utterance(self):
        with tempfile.TemporaryDirectory() as directory:
            prediction,report,_,_=await self.run_tail(Path(directory),failure=True)
            self.assertEqual(report['status'],'failed',report)
            self.assertEqual([r['content'] for r in prediction['utterances']],['Intermediate'])
            self.assertEqual(report['tool_tail']['status'],'failed')


class ESTPOfficialMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=Path(__file__).resolve().parents[2]/'ego_agent_survey/bench_data/estpbench/estp_dataset/benchmark'
        if not source.exists():raise unittest.SkipTest('Official ESTP source not installed')
        cls.official=load_official(source)

    def test_official_timing_penalizes_late_reply(self):
        class Judge:
            def evaluate(self,*args):return 5
        item={'video_uid':'v','clip_uid':'c'}
        qa={'Task Type':'Object Recognition','question':'what','clip_end_time':20,
            'conversation':[{'role':'assistant','content':'cup','start_time':2,'end_time':3}]}
        good=evaluate_case(self.official,'sq',item,qa,[{'content':'cup','time':2}],Judge())
        late=evaluate_case(self.official,'sq',item,qa,[{'content':'cup','time':16}],Judge())
        self.assertEqual(aggregate(self.official,'sq',good)['question_micro_estp_f1'],100)
        self.assertEqual(aggregate(self.official,'sq',late)['question_micro_estp_f1'],0)

    def test_empty_prediction_is_retained_and_zero(self):
        class Judge:
            def evaluate(self,*args):raise AssertionError('No matching answer needs no judge')
        item={'video_uid':'v','clip_uid':'c'}
        qa={'Task Type':'Object Recognition','question':'what','clip_end_time':20,
            'conversation':[{'role':'assistant','content':'cup','start_time':2,'end_time':3}]}
        rows=evaluate_case(self.official,'sq',item,qa,[],Judge())
        scores=aggregate(self.official,'sq',rows)
        self.assertEqual(scores['questions'],1);self.assertEqual(scores['question_micro_estp_f1'],0)

    def test_cq_questions_scored_in_their_own_intervals(self):
        class Judge:
            calls=[]
            def evaluate(self,q,g,p):self.calls.append((q,g,p));return 5
        judge=Judge();item={'video_uid':'v','clip_uid':'c'}
        qa={'Task Type':'Object Relative Context','clip_start_time':0,'clip_end_time':20,'conversation':[
            {'role':'user','content':'first','time':0},{'role':'assistant','content':'cup','start_time':2,'end_time':3},
            {'role':'user','content':'second','time':10},{'role':'assistant','content':'bowl','start_time':12,'end_time':13}]}
        rows=evaluate_case(self.official,'cq',item,qa,[{'content':'cup','time':2},{'content':'bowl','time':12}],judge)
        self.assertEqual(len(rows),2);self.assertEqual(judge.calls,[('first','cup','cup'),('second','bowl','bowl')])


if __name__=='__main__':unittest.main()

import copy
import unittest
from pathlib import Path

from ..estp import sample_boundary, observations, drain
from ..estp_scoring import load_official, evaluate_case, aggregate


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
            async def wait_idle(self,timeout):return True
            async def acknowledge(self,id):self.jobs[id]['status']='delivered'
        result=await drain(Fake(),10)
        self.assertEqual(result[0]['time'],9.5)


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

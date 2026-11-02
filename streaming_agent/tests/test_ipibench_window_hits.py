"""Window hits use delivered replies; early/outside alerts remain diagnostics."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from streaming_agent.ipibench_scoring import (
    NO_TRIGGER, evaluate_task, evaluate_window_hits, window_hit_prediction,
)
from .test_ipibench import REPO, wrap, perfect


def row(task):
    return copy.deepcopy(json.loads(next((REPO/'Benchmark').rglob(task+'.json')).read_text())[0])

def event(t, text='The requested event is happening.', receipt=None):
    return {'time':t,'text':text,'proactive':True,**({'receipt_id':receipt} if receipt else {})}


@unittest.skipUnless((REPO/'Benchmark').is_dir() and (REPO/'Evaluate').is_dir(), 'Set IPIBENCH_ROOT for optional released benchmark/scorer integration tests')
class WindowHitTests(unittest.TestCase):
    def evaluate(self, item, prediction):
        with tempfile.TemporaryDirectory() as temp:
            return evaluate_window_hits([item],{item['id']:prediction},REPO/'Evaluate',temp)

    def test_early_first_alert_does_not_hide_later_window_hit(self):
        ann=row('Proactive_Timing');t=ann['answer'][0]['trigger_time']
        item=wrap('Proactive_Timing',ann)
        pred={'events':[event(t-10),event(t)]};original=copy.deepcopy(pred)
        native,audit=window_hit_prediction(item,pred,REPO/'Evaluate')
        self.assertEqual(native['result_time'],t)
        self.assertEqual(audit['target_hits'],1)
        self.assertEqual(len(audit['outside_target_windows']),1)
        self.assertEqual(pred,original)

    def test_window_boundaries_are_inclusive(self):
        ann=row('Multi_task_Management');item=wrap('Multi_task_Management',ann,'Proactive_Task_Management')
        pred={'events':[event(ann['answer'][0]['trigger_time']-1),event(ann['answer'][1]['trigger_time']+1)]}
        self.assertEqual(self.evaluate(item,pred)['score'],100.)

    def test_late_reply_outside_window_remains_a_miss(self):
        ann=row('Proactive_Timing');item=wrap('Proactive_Timing',ann)
        native,audit=window_hit_prediction(item,{'events':[event(ann['answer'][0]['trigger_time']+1.01)]},REPO/'Evaluate')
        self.assertEqual(native['result_time'],NO_TRIGGER)
        self.assertEqual(audit['target_hits'],0)

    def test_repeated_alert_extras_do_not_fail_all_target_hits(self):
        ann=row('Repeated_Proactiveness');item=wrap('Repeated_Proactiveness',ann)
        pred=perfect(item)
        for e in pred['events']:e['text']='The event is happening.'
        pred['events'].insert(0,event(-20))
        pred['events'].append(event(ann['video_ed']+50))
        result=self.evaluate(item,pred)
        self.assertEqual(result['score'],100.)
        self.assertEqual(result['outside_window_replies'],2)

    def test_one_reply_cannot_satisfy_two_overlapping_target_windows(self):
        ann=row('Multi_task_Management');ann['question'][0]['t']=0
        ann['answer']=[{'trigger_time':10},{'trigger_time':12}]
        item=wrap('Multi_task_Management',ann,'Proactive_Task_Management')
        native,audit=window_hit_prediction(item,{'events':[event(11)]},REPO/'Evaluate')
        self.assertEqual(audit['target_hits'],1)
        self.assertEqual(native['result_time'].count(NO_TRIGGER),1)
        self.assertEqual(self.evaluate(item,{'events':[event(11)]})['score'],0.)

    def test_overlapping_windows_use_maximum_matching_not_a_greedy_loss(self):
        ann=row('Multi_task_Management');ann['question'][0]['t']=0
        ann['answer']=[{'trigger_time':12},{'trigger_time':10}]
        item=wrap('Multi_task_Management',ann,'Proactive_Task_Management')
        native,audit=window_hit_prediction(item,{'events':[event(11),event(13)]},REPO/'Evaluate')
        self.assertEqual(audit['target_hits'],2)
        self.assertEqual(native['result_time'],[13,11])

    def test_duplicate_receipt_cannot_be_double_counted(self):
        ann=row('Multi_task_Management');ann['question'][0]['t']=0
        ann['answer']=[{'trigger_time':10},{'trigger_time':12}]
        item=wrap('Multi_task_Management',ann,'Proactive_Task_Management')
        _,audit=window_hit_prediction(item,{'events':[event(11,receipt='reply_1'),event(11,receipt='reply_1')]},REPO/'Evaluate')
        self.assertEqual(audit['target_hits'],1)

    def test_cancelled_target_still_requires_silence_after_cancellation(self):
        ann=row('Task_Cancellation');item=wrap('Task_Cancellation',ann,'Proactive_Task_Management')
        t=ann['answer'][0]['trigger_time'];pred={'events':[event(t-5),event(t)]}
        self.assertEqual(self.evaluate(item,pred)['score'],100.)
        pred['events'].append(event(ann['question'][1]['t']))
        self.assertEqual(self.evaluate(item,pred)['score'],0.)

    def test_modification_never_uses_a_pre_change_reply_for_the_new_target(self):
        ann=row('Task_Modification');ann['question'][0]['t']=0;ann['question'][1]['t']=20
        ann['answer']=[{'trigger_time':10},{'trigger_time':20}]
        item=wrap('Task_Modification',ann,'Proactive_Task_Management')
        native,audit=window_hit_prediction(item,{'events':[event(10),event(19)]},REPO/'Evaluate')
        self.assertEqual(native['result_time'],[10,NO_TRIGGER])
        self.assertEqual(audit['target_hits'],1)

    def test_understanding_uses_any_content_correct_reply_within_the_window(self):
        ann=next(copy.deepcopy(r) for r in json.loads(next((REPO/'Benchmark').rglob('Proactive_Understanding.json')).read_text()) if r['task'].endswith('/State'))
        item=wrap('Proactive_Understanding',ann);t=ann['answer'][0]['trigger_time']
        pred={'events':[event(t,'incorrect attribute'),event(t,ann['answer'][0]['text'])]}
        native,audit=window_hit_prediction(item,pred,REPO/'Evaluate')
        self.assertEqual(native['result_text'],ann['answer'][0]['text'])
        self.assertEqual(audit['targets'][0]['selected_event_index'],1)
        self.assertEqual(audit['target_hits'],1)

    def test_missing_or_empty_reply_cannot_match_a_zero_target(self):
        ann=row('Proactive_Timing');ann['question'][0]['t']=0;ann['answer'][0]['trigger_time']=0
        item=wrap('Proactive_Timing',ann)
        for pred in [{'events':[]},{'events':[event(0,'')]}]:
            self.assertEqual(window_hit_prediction(item,pred,REPO/'Evaluate')[0]['result_time'],NO_TRIGGER)

    def test_reactive_answer_selection_stays_at_the_first_formal_submission(self):
        ann=row('Reactive_after_Proactive');item=wrap('Reactive_after_Proactive',ann,'Interleaved_Reactive_Proactive')
        pred=perfect(item)
        for e in pred['events']:
            if e['proactive']:e['text']='The event happened.'
        first=next(e for e in pred['events'] if e['reactive_final'])
        first['text']='a wrong answer'
        pred['events'].append({**first,'text':ann['answer'][1]['text_list'][0]})
        native,_=window_hit_prediction(item,pred,REPO/'Evaluate')
        self.assertEqual(native['result'][1],'a wrong answer')

    def test_official_first_metric_remains_separate_and_unmodified(self):
        ann=row('Task_Cancellation');item=wrap('Task_Cancellation',ann,'Proactive_Task_Management')
        t=ann['answer'][0]['trigger_time'];pred={'events':[event(t-5),event(t)]}
        with tempfile.TemporaryDirectory() as temp:
            official=evaluate_task([item],{item['id']:pred},REPO/'Evaluate',Path(temp)/'official')
            window=evaluate_window_hits([item],{item['id']:pred},REPO/'Evaluate',Path(temp)/'window')
        self.assertEqual(official['score'],0.)
        self.assertEqual(window['score'],100.)
        self.assertIn('modified full-stream metric',window['metric'])

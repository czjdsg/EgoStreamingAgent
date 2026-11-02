"""Convert delivered harness actions to the released IPIBench result fields."""
import copy
from collections import defaultdict
from datetime import datetime,timezone
from functools import lru_cache
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys

NO_ANSWER='∅'
NO_TRIGGER=-999
WINDOW_RADIUS_SECONDS=1.0


@lru_cache(maxsize=4)
def _understanding_checker(official_root):
    path=Path(official_root)/'Proactive_Monitoring/Proactive_Understanding.py'
    spec=importlib.util.spec_from_file_location('ipibench_understanding_window_check',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def window_hit_prediction(item,prediction,official_root):
    """Score-time one-to-one window matching; never feeds labels into inference.

    Extra alerts do not hide later hits. Content checks and post-cancel silence
    remain unchanged. Each delivered receipt can satisfy at most one target.
    The original prediction is preserved; this returns an explicit projection
    for the released checker plus a complete selection audit.
    """
    ann=item.get('annotation',item);task=item['task'];events=prediction.get('events',[])
    targets=[(i,a) for i,a in enumerate(ann['answer']) if a.get('type','proactive')!='reactive']
    if task=='Task_Cancellation':targets=targets[:1]
    if task in {'Task_Modification','Multi_task_Management'}:targets=targets[:2]
    boundary=float(ann['question'][1]['t']) if task in {'Task_Cancellation','Task_Modification'} else None
    monitor_questions=[q for q in ann['question'] if q.get('type')=='proactive']
    start=min(float(q['t']) for q in monitor_questions) if monitor_questions else float(ann['question'][0]['t'])
    proactive=[];seen=set()
    for index,event in enumerate(events):
        value=event.get('time')
        if not event.get('proactive') or not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or not str(event.get('text','')).strip():continue
        receipt=event.get('receipt_id')
        if receipt is not None:
            if receipt in seen:continue
            seen.add(receipt)
        proactive.append(index)
    candidates=[];time_candidates=[]
    for slot,(_,target) in enumerate(targets):
        center=float(target['trigger_time']);window=[]
        for index in proactive:
            event=events[index];t=event['time']
            if t<start or abs(t-center)>WINDOW_RADIUS_SECONDS:continue
            if boundary is not None:
                if slot==0 and t>=boundary:continue
                if slot>0 and t<boundary:continue
            window.append(index)
        window.sort(key=lambda index:(events[index]['time'],index))
        time_candidates.append(window)
        if task=='Proactive_Understanding':
            checker=_understanding_checker(str(Path(official_root).resolve()))
            subtype=checker.extract_task_type(ann['task'])
            window=[index for index in window if checker.sample_fully_correct(subtype,
                {**ann,'result_time':events[index]['time'],'result_text':events[index]['text'].strip()},ann)]
        candidates.append(window)
    # Maximum bipartite matching avoids crediting one reply twice when windows
    # overlap, and avoids greedy matching losing an otherwise valid target.
    owner={}
    def assign(slot,visited):
        for index in candidates[slot]:
            if index in visited:continue
            visited.add(index)
            if index not in owner or assign(owner[index],visited):
                owner[index]=slot;return True
        return False
    for slot in range(len(targets)):assign(slot,set())
    chosen={slot:index for index,slot in owner.items()}
    selected=[copy.deepcopy(events[chosen[slot]]) for slot in range(len(targets)) if slot in chosen]
    # Missing slots remain explicit sentinels in the projected official fields.
    native=official_result(item,prediction)
    times=[events[chosen[slot]]['time'] if slot in chosen else NO_TRIGGER for slot in range(len(targets))]
    if task in {'Proactive_Timing','Proactive_Understanding','Task_Cancellation'}:
        native['result_time']=times[0] if times else NO_TRIGGER
        if task in {'Proactive_Timing','Proactive_Understanding'}:
            native['result_text']=selected[0]['text'].strip() if selected else NO_ANSWER
    elif task in {'Repeated_Proactiveness','Multi_task_Management','Task_Modification'}:native['result_time']=times
    elif task=='Reactive_to_Proactive':native['result'][1]=times[0] if times else NO_TRIGGER
    elif task in {'Reactive_after_Proactive','Reactive_under_Proactive'}:native['result'][0]=times[0] if times else NO_TRIGGER
    else:raise ValueError('Unknown IPIBench task '+str(task))
    inside={index for rows in time_candidates for index in rows}
    audit={'id':item.get('id',ann['id']),'task':task,'radius_seconds':WINDOW_RADIUS_SECONDS,
        'targets':[{'answer_index':answer_index,'trigger_time':answer['trigger_time'],
            'window':[answer['trigger_time']-WINDOW_RADIUS_SECONDS,answer['trigger_time']+WINDOW_RADIUS_SECONDS],
            'time_candidate_event_indices':time_candidates[slot],'valid_candidate_event_indices':candidates[slot],
            'selected_event_index':chosen.get(slot),'selected_reply':copy.deepcopy(events[chosen[slot]]) if slot in chosen else None,
            'hit':slot in chosen} for slot,(answer_index,answer) in enumerate(targets)],
        'target_hits':len(chosen),'target_count':len(targets),'delivered_proactive_replies':len(proactive),
        'outside_target_windows':[{'event_index':index,**copy.deepcopy(events[index])} for index in proactive if index not in inside],
        'unselected_inside_windows':[{'event_index':index,**copy.deepcopy(events[index])} for index in proactive if index in inside and index not in owner],
        'post_cancel_replies':[copy.deepcopy(events[index]) for index in proactive if task=='Task_Cancellation' and events[index]['time']>=boundary]}
    return native,audit


def official_result(item,prediction):
    """Use only delivered actions/input provenance; target answers are never used to select predictions."""
    ann=item.get('annotation',item);task=item['task'];result=copy.deepcopy(ann)
    events=prediction.get('events',[]);proactive=[e for e in events if e.get('proactive')]
    def first(rows):return rows[0]['time'] if rows else NO_TRIGGER
    def reactive(index):
        uid=prediction.get('question_input_ids',{}).get(str(index))
        event=next((e for e in events if uid is not None and e.get('reactive_final') and uid in e.get('source_input_ids',[])),None)
        # Some released matchers accept an empty string as a substring of ANY
        # reference. A missing delivered answer must not accidentally earn credit.
        return event['text'].strip() if event and event['text'].strip() else NO_ANSWER
    if task in ['Proactive_Timing','Proactive_Understanding']:
        result.update(result_time=first(proactive),result_text=proactive[0]['text'].strip() if proactive else NO_ANSWER)
    elif task=='Repeated_Proactiveness':result['result_time']=[e['time'] for e in proactive]
    elif task=='Multi_task_Management':result['result_time']=[e['time'] for e in proactive]
    elif task=='Task_Cancellation':
        boundary=float(ann['question'][1]['t'])
        result['result_time']=first([e for e in proactive if e['time']<boundary])
        later=[e for e in proactive if e['time']>=boundary]
        result['cancel']=['<attention>' for e in later] if later else ['<silence>']
    elif task=='Task_Modification':
        boundary=float(ann['question'][1]['t'])
        result['result_time']=[first([e for e in proactive if e['time']<boundary]),
                               first([e for e in proactive if e['time']>=boundary])]
    elif task=='Reactive_to_Proactive':result['result']=[reactive(0),first(proactive)]
    elif task=='Reactive_under_Proactive':
        indices=[i for i,q in enumerate(ann['question']) if q.get('type')=='reactive']
        result['result']=[first(proactive),*[reactive(i) for i in indices]]
    elif task=='Reactive_after_Proactive':result['result']=[first(proactive),reactive(1)]
    else:raise ValueError('Unknown IPIBench task '+str(task))
    return result


def evaluate_task(items,predictions,official_root,directory):
    """Run the unchanged released CLI; the last percentage is its primary strict/average score."""
    native=[official_result(item,predictions[item['id']]) for item in items]
    return _evaluate_native(items,native,official_root,directory)


def evaluate_window_hits(items,predictions,official_root,directory):
    """Primary full-stream window-hit metric, labeled separately from official-first."""
    native=[];audits=[]
    for item in items:
        row,audit=window_hit_prediction(item,predictions[item['id']],official_root)
        native.append(row);audits.append(audit)
    result=_evaluate_native(items,native,official_root,directory)
    selection=Path(directory)/'window-selection.json'
    selection.write_text(json.dumps(audits,ensure_ascii=False,indent=2)+'\n')
    result.update(metric='Window-hit projection with released content/aggregation checks; modified full-stream metric, not official-first',
        selection='any_valid_delivered_reply_in_window',radius_seconds=WINDOW_RADIUS_SECONDS,
        selection_audit=str(selection),target_hits=sum(a['target_hits'] for a in audits),
        target_count=sum(a['target_count'] for a in audits),
        outside_window_replies=sum(len(a['outside_target_windows']) for a in audits),
        unselected_inside_window_replies=sum(len(a['unselected_inside_windows']) for a in audits))
    return result


def _evaluate_native(items,native,official_root,directory):
    if not items:raise ValueError('Cannot score an empty task')
    group,task=items[0]['group'],items[0]['task']
    if any((i['group'],i['task'])!=(group,task) for i in items):raise ValueError('Mixed task inputs')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    benchmark=[item['annotation'] for item in items]
    result_path=directory/'result.json';benchmark_path=directory/'benchmark.json'
    result_path.write_text(json.dumps(native,ensure_ascii=False,indent=2)+'\n')
    benchmark_path.write_text(json.dumps(benchmark,ensure_ascii=False,indent=2)+'\n')
    script=Path(official_root)/group/(task+'.py')
    completed=subprocess.run([sys.executable,str(script),'--result',str(result_path),'--benchmark',str(benchmark_path)],
        capture_output=True,text=True,timeout=60)
    (directory/'official-stdout.txt').write_text(completed.stdout)
    (directory/'official-stderr.txt').write_text(completed.stderr)
    if completed.returncode or 'Error:' in completed.stdout:raise RuntimeError('Official IPI scorer failed; see '+str(directory))
    percentages=re.findall(r'([0-9]+(?:\.[0-9]+)?)\s*%',completed.stdout)
    if not percentages:raise RuntimeError('Official scorer returned no percentage')
    return {'group':group,'task':task,'cases':len(items),'score':float(percentages[-1]),
        'metric':'Released official primary strict/average percentage','result_file':str(result_path),
        'official_stdout':str(directory/'official-stdout.txt')}


def rescore_run(run_directory,directory):
    """Read completed attempts without model calls or changing raw predictions."""
    import hashlib
    import sqlite3
    root=Path(run_directory).resolve();destination=Path(directory).resolve()
    if destination.exists():raise FileExistsError('Use a fresh scoring directory')
    items=json.loads((root/'inputs/selected.json').read_text())
    with sqlite3.connect('file:'+str(root/'queue.sqlite')+'?mode=ro',uri=True) as db:
        rows=db.execute('SELECT id,directory FROM jobs WHERE state="completed"').fetchall()
    completed=dict(rows);predictions={};protected={};groups=defaultdict(list)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [root/'scores.json']:
        if path.exists():protected[str(path)]=sha(path)
    for item in items:
        if item['id'] not in completed:continue
        folder=Path(completed[item['id']]);report=json.loads((folder/'report.json').read_text())
        if report['status']!='completed':raise ValueError('Queue/report completion mismatch')
        for name in ['prediction.json','report.json']:
            path=folder/name;protected[str(path)]=sha(path)
        predictions[item['id']]=json.loads((folder/'prediction.json').read_text())
        groups[(item['group'],item['task'])].append(item)
    if not predictions:raise ValueError('No completed cases to score')
    destination.mkdir(parents=True)
    tasks={}
    for (group,task),selected in groups.items():
        official=evaluate_task(selected,predictions,root/'official/Evaluate',destination/'official-first'/group/task)
        window=evaluate_window_hits(selected,predictions,root/'official/Evaluate',destination/'window-hit'/group/task)
        tasks[task]={'group':group,'cases':len(selected),'official_first':official,'window_hit':window,
            'score_change':round(window['score']-official['score'],6)}
    families={}
    for group in {g for g,_ in groups}:
        included=[t for t in tasks.values() if t['group']==group]
        families[group]={'covered_subtasks':len(included),
            'official_first_macro':sum(t['official_first']['score'] for t in included)/3 if len(included)==3 else None,
            'window_hit_macro':sum(t['window_hit']['score'] for t in included)/3 if len(included)==3 else None}
    assert all(sha(Path(path))==expected for path,expected in protected.items()),'Original artifact changed while scoring'
    result={'updated_at':datetime.now(timezone.utc).isoformat(),'completed_cases':len(predictions),
        'primary_metric':'window_hit','window_radius_seconds':WINDOW_RADIUS_SECONDS,
        'rules':{'positive_target':'Any valid delivered proactive reply inside trigger_time ±1s; one receipt per target.',
            'extra_replies':'Outside-window and unselected replies are diagnostics, not a veto on positive hits.',
            'cancellation':'Keep the original requirement: no proactive reply after cancellation.',
            'understanding':'At least one in-window reply must also pass the released content checker.',
            'reactive':'Keep the first delivered terminate-turn answer for each trusted input; do not cherry-pick later corrected answers.',
            'aggregation':'Keep released subtype/strict aggregation. Window-hit is a modified full-stream metric, not official-first.'},
        'tasks':tasks,'families':families,'model_calls':0,'embedding_calls':0,
        'original_scores_and_predictions_unchanged':True}
    (destination/'scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (destination/'protected-files.json').write_text(json.dumps(protected,indent=2)+'\n')
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description='Rescore completed IPIBench traces: window-hit primary, official-first retained.')
    parser.add_argument('--run',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=rescore_run(args.run,args.output)
    print(json.dumps({'completed_cases':result['completed_cases'],'primary_metric':result['primary_metric'],
        'tasks':{name:{'cases':r['cases'],'official_first':r['official_first']['score'],'window_hit':r['window_hit']['score']}
            for name,r in result['tasks'].items()},'model_calls':0},ensure_ascii=False))


if __name__=='__main__':main()

"""Benchmark submission is the first delivered speech with task termination."""
POLICY='first_delivered_termination_speech'


def ordered_receipts(session):
    """JSON checkpoint key sorting must not change the first submitted answer."""
    import re
    receipts=list(session.receipts)
    if all(isinstance(session.jobs.get(r,{}).get('delivery_index'),int) for r in receipts):
        return sorted(receipts,key=lambda r:session.jobs[r]['delivery_index'])
    def order(receipt):
        match=re.search(r'(\d+)$',receipt)
        return (0,int(match[1])) if match else (1,receipt)
    return sorted(receipts,key=order)


def terminal_tasks(job):
    return set(job.get('termination_task_ids',())) & set(job.get('task_revisions',{}))


def delivered_terminal_tasks(session):
    return set().union(*(terminal_tasks(j) for j in session.jobs.values()
        if j.get('kind')=='answer' and j.get('status')=='delivered'))


def first_submission(session,source_input_ids=None,*,task_ids=None):
    """Reconstruct from persisted receipts; checkpoint resumes do not reset locks."""
    expected=set(source_input_ids) if source_input_ids is not None else None
    focused=set(task_ids) if task_ids is not None else None
    for receipt in ordered_receipts(session):
        job=session.jobs.get(receipt,{})
        if job.get('status')!='delivered' or not terminal_tasks(job):continue
        if focused is not None and not focused.intersection(terminal_tasks(job)):continue
        if expected is not None and not expected.intersection(job.get('source_input_ids',())):continue
        return {'receipt_id':receipt,'text':job['result']['text'],'task_ids':sorted(terminal_tasks(job))}
    return None


def trace_submissions(path):
    """Read accepted termination/delivery events, never raw attempted answers."""
    import json
    wanted=['instructions_committed','answer_ready','answer_delivered','user_input']
    markers=tuple(x for event in wanted for x in ['"event": "'+event+'"','"event":"'+event+'"'])
    terminations={};ready={};submissions=[];users={}
    with open(path) as file:
        for line in file:
            if not any(marker in line for marker in markers):continue
            try:event=json.loads(line)
            except ValueError:continue
            kind=event['event'];turn=event.get('turn_id')
            if kind=='user_input':
                value=event.get('input',event)
                ident=value.get('id') or event.get('input_id')
                if ident:users[ident]={**value,'id':ident}
            elif kind=='instructions_committed':
                targets={op['task_id'] for op in event.get('operations',[]) if op.get('op')=='terminate'}
                terminations[turn]=targets
                for task in event.get('tasks',[]):
                    if task['id'] in targets and task['status']=='completed':
                        submissions.append({'seq':event['seq'],'turn':turn,'receipt_id':None,'text':'',
                            'task_ids':[task['id']],'source_input_ids':task.get('source_input_ids',[]),
                            'video_time':event.get('video_time'),'kind':'silent_termination'})
            elif kind=='answer_ready':
                own=set(event.get('task_ids') or ([event['task_id']] if event.get('task_id') else []))
                terms=set(event.get('termination_task_ids',terminations.get(turn,()))) & own
                ready[event['receipt_id']]={'seq':event['seq'],'turn':turn,'receipt_id':event['receipt_id'],
                    'text':event['text'],'task_ids':sorted(terms),'source_input_ids':event.get('source_input_ids',[]),
                    'video_time':event.get('video_time'),'kind':'delivered_termination_speech'}
            elif kind=='answer_delivered':
                reply=ready.get(event['receipt_id'])
                if reply and reply['task_ids']:
                    submissions.append({**reply,'seq':event['seq']})
    submissions.sort(key=lambda s:s['seq'])
    return submissions,users

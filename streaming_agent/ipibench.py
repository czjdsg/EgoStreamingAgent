"""Causal full-timeline IPIBench replay through the unchanged JSON ReAct Session."""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import time

from .agent_context import AgentConfig
from .answer_selection import terminal_tasks
from .checkpoints import load, prepare_save
from .foreground import ForegroundClient
from .runtime import HarnessError,Session
from .settings import resolve_settings,profile_store
from .types import Frame
from .wearable import dump
from .workers import Workers

ADAPTER_REVISION='ipibench-explicit-focus-eof-tools-v4-20261106'
TASK_INSTRUCTIONS='''A monitoring request is a standing reminder, not an immediate question. Register a separate
watch task for each distinct condition, including multiple conditions in one user message. Use a
one-time or repeated watch according to the request. Reply directly in speech when the requested
condition occurs, explicitly selecting its task ID(s) in speech.focus. Use speech.focus:[] only
for independent chat. For repeated events, notify once per distinct occurrence, using earlier replies
to avoid duplicates while the same occurrence continues. Keep other watches active after one reminder.
Honor later cancellation and modification instructions. Handle inserted immediate questions as
question tasks; answer briefly with terminate in the same output, keeping unrelated watches active.
Stay silent for registration, acknowledgement, cancellation and updates. Speak only for a requested
event that is now observed, or an immediate answer. Include any requested attribute in the reminder.
Use the JSON schema; never emit attention/silence tags. Do not infer that elapsed time alone is an event.
'''


def user_text(text):
    """Translate the released baseline's wire tags into instructions for real speech/silence."""
    text=re.sub(r'output\s*<attention>\s+followed\s+by','reply with',text,flags=re.I)
    text=re.sub(r'output\s*<attention>','notify me briefly',text,flags=re.I)
    text=re.sub(r'output\s*<silence>','remain silent',text,flags=re.I)
    return text.replace('<attention>','a notification').replace('<silence>','silence')


def observation_plan(item):
    """No answer labels or trigger timestamps participate in input scheduling."""
    ann=item.get('annotation',item);start,end=int(ann['video_st']),int(ann['video_ed'])
    questions=ann['question'];origin=min([float(start)]+[float(q['t']) for q in questions])
    if end<start or any(float(q['t'])>end for q in questions):raise ValueError('Invalid sample/user times')
    timeline={float(t):{'frame_time':t,'question_indices':[]} for t in range(start,end+1)}
    for index,question in enumerate(questions):
        timeline.setdefault(float(question['t']),{'frame_time':None,'question_indices':[]})['question_indices'].append(index)
    result=[]
    for timestamp,value in sorted(timeline.items()):
        indices=value['question_indices'] or [None]
        for offset,index in enumerate(indices):
            result.append({'time':timestamp-origin,'source_time':timestamp,
                'frame_time':value['frame_time'] if offset==0 else None,'question_index':index,
                'text':user_text(questions[index]['text']) if index is not None else None})
    return result


def load_frame(directory,timestamp,origin,max_pixels=262144):
    from PIL import Image
    matches=[Path(directory)/(str(timestamp)+extension) for extension in ['.jpg','.png','.jpeg']]
    path=next((p for p in matches if p.is_file()),None)
    if path is None:raise FileNotFoundError(f'Missing original frame at {timestamp}')
    with Image.open(path) as source:
        image=source.convert('RGB')
        scale=min(1.,(max_pixels/(image.width*image.height))**.5)
        if scale<1:image=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))))
        buf=io.BytesIO();image.save(buf,format='JPEG',quality=90)
    return Frame(f'f{timestamp}',timestamp-origin,'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),timestamp)


async def drain(session,timeout,origin,*,on_delivery=None):
    deadline=None if timeout is None else time.monotonic()+timeout;events=[]
    for _ in range(session.config.max_result_turns+2):
        remaining=None if deadline is None else max(0,deadline-time.monotonic())
        if not await session.wait_idle(remaining, include_tools=False):raise TimeoutError('IPI foreground exceeded budget')
        if session.last_decision and session.last_decision['status']=='error':
            raise HarnessError(session.last_decision.get('error_code','foreground_error'),session.last_decision['error'])
        ready=[job for job in session.jobs.values() if job['kind']=='answer' and job['status']=='ready']
        if not ready:return events
        for job in ready:
            tasks={ident:session.instructions[ident] for ident in job['task_revisions'] if ident in session.instructions}
            question_ids={ident for ident,task in tasks.items() if task['kind']=='question'}
            await session.acknowledge(job['id'])
            event={'time':job.get('delivery_video_time',job['video_time'])+origin,
                'decision_time':job['video_time']+origin,'text':job['result']['text'],'receipt_id':job['id'],
                'task_ids':list(tasks),'source_input_ids':list(job.get('source_input_ids',[])),
                'proactive':any(task['kind']!='question' for task in tasks.values()),
                'reactive_final':bool(question_ids&terminal_tasks(job))}
            events.append(event)
            if on_delivery is not None:on_delivery(event)
    raise RuntimeError('IPI reply delivery did not settle')


async def run_item(item,settings,directory,*,timeout=86400,resume_from=None,stop_file=None,max_observations=None):
    directory=Path(directory)
    if (directory/'report.json').exists():raise FileExistsError('Preserve previous attempts')
    directory.mkdir(parents=True,exist_ok=True)
    plan=observation_plan(item);origin=plan[0]['source_time']-plan[0]['time']
    contract=hashlib.sha256(json.dumps({'id':item['id'],'plan':plan,'adapter':ADAPTER_REVISION},sort_keys=True).encode()).hexdigest()
    report={'id':item['id'],'task':item['task'],'group':item['group'],'status':'running','adapter_revision':ADAPTER_REVISION,
        'observations':[],'frames_seen':0,'observations_done':0,'inference_seconds':0.,'origin':origin,
        'expected_observations':len(plan),'expected_frames':sum(p['frame_time'] is not None for p in plan),
        'sample_budget_seconds':timeout,
        'input_protocol':'Full sample at fixed 1fps; no trigger-centered observation selection.'}
    prediction={'id':item['id'],'task':item['task'],'events':[],'question_input_ids':{}}
    session=foreground=workers=profile=None;begin=time.monotonic();cursor=0

    async def persist(index,*,required=False):
        started=time.monotonic()
        try:
            can_save=await prepare_save(session,wait=required,
                timeout=None if timeout is None else max(0,timeout-report['inference_seconds']))
        finally:report['inference_seconds']+=time.monotonic()-started
        if can_save:
            await session.save_checkpoint(directory/'checkpoints/latest.json',progress={'contract':contract,
                'next_observation':index,'report':copy.deepcopy(report),'prediction':copy.deepcopy(prediction)})

    try:
        settings = resolve_settings(settings, benchmark='ipibench')
        if resume_from:
            _, checkpoint = load(resume_from)
            # Resume with the capture clock that produced the saved observations.
            settings['runtime'].update({
                key: value for key, value in checkpoint['config'].items() if key.startswith('real_time_')
            })
        settings['foreground']['task_instructions'] = TASK_INSTRUCTIONS
        settings['transcription']=None
        cfg=AgentConfig(**settings['runtime'])
        if cfg.input_buffer_frames!=1:raise ValueError('IPI replay requires one frame per batch')
        foreground=ForegroundClient(settings['foreground']);workers=Workers(settings,directory/'evidence')
        profile=profile_store(settings,directory/'profile')
        session=Session('sample',foreground,workers,directory/'trace',cfg,profiles=profile)
        dump(directory/'observation_plan.json',plan)
        dump(directory/'execution_settings.json',{'runtime':vars(cfg),'adapter_revision':ADAPTER_REVISION,
            'foreground':{k:settings['foreground'].get(k) for k in ['model','base_url','temperature','thinking','enable_thinking','image_transport','task_instructions']},
            'source_files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}})
        if resume_from:
            saved=session.restore_checkpoint(resume_from)
            if saved['contract']!=contract:raise ValueError('Checkpoint belongs to another IPI input plan')
            report.update(saved['report']);report.update(status='running',resumed_from=str(resume_from))
            prediction=saved['prediction'];cursor=saved['next_observation']
        for index in range(cursor,len(plan)):
            if max_observations is not None and index>=max_observations:
                report['status']='preflight_partial'
                await persist(index,required=True)
                break
            step=plan[index];frames=[] if step['frame_time'] is None else [load_frame(item['image_directory'],step['frame_time'],origin)]
            uid=f'u{len(session.inputs)+1}' if step['text'] else None
            remaining=None if timeout is None else timeout-report['inference_seconds'];start=time.monotonic()
            if remaining is not None and remaining<=0:raise TimeoutError('IPI sample inference budget exhausted')
            try:
                async with asyncio.timeout(remaining):
                    await session.submit(frames=frames,text=step['text'],video_time=step['time'],request_id=f'ipi-{index}',
                        end_of_stream=index+1==len(plan))
                    if uid is not None:prediction['question_input_ids'][str(step['question_index'])]=uid
                    def delivered(event):
                        prediction['events'].append(event)
                        dump(directory/'prediction.json',prediction)
                    events=await drain(session,remaining,origin,on_delivery=delivered)
                    if index+1==len(plan):
                        async def tail_round(budget):
                            events.extend(await drain(session,budget,origin,on_delivery=delivered))
                        report['tool_tail']=await session.finish_stream(
                            timeout=None if remaining is None else max(0,remaining-(time.monotonic()-start)),
                            on_round=tail_round)
            finally:report['inference_seconds']+=time.monotonic()-start
            if uid is not None:prediction['question_input_ids'][str(step['question_index'])]=uid
            report['observations'].append({'index':index,'video_time':step['time'],'source_time':step['source_time'],
                'frame_ids':[f.id for f in frames],'question_index':step['question_index'],
                'replies':len(events),'foreground_turns':session.turn_count,'elapsed_seconds':time.monotonic()-start})
            report.update(frames_seen=report['frames_seen']+len(frames),observations_done=index+1,**session.skip_report())
            dump(directory/'prediction.json',prediction);dump(directory/'progress.json',report)
            pausing=bool(stop_file and Path(stop_file).exists())
            if (index+1)%16==0 or uid is not None or events or index+1==len(plan) or pausing:
                await persist(index+1,required=pausing or index+1==len(plan))
            if pausing and index+1<len(plan):report['status']='paused';break
        else:report['status']='completed'
    except asyncio.CancelledError:
        report.update(status='interrupted',error='Supervisor stopped; resume from last idle checkpoint.')
        raise
    except Exception as exc:
        report.update(status='failed',error_code=getattr(exc,'code','evaluation_error'),error=f'{type(exc).__name__}: {exc}')
    finally:
        if session:
            report.update(session.skip_report());report['model_calls']=session.model_calls
            report['tool_errors']=[{'kind':j['kind'],'error':j.get('error')} for j in session.jobs.values() if j['status']=='failed']
            report['pending_tools']=[{'id':j['id'],'kind':j['kind'],'status':j['status']}
                for j in session.jobs.values() if j['kind']!='answer' and j['status'] in {'queued','running'}]
            report['unconsumed_tool_results']=[j['id'] for j in session.jobs.values()
                if j['kind']!='answer' and j['status']=='completed' and j['id'] not in session.prompt.consumed_results]
            await session.close()
        if profile:profile.close()
        if workers:await workers.close()
        if foreground:await foreground.close()
        report.update(wall_seconds=time.monotonic()-begin)
        dump(directory/'prediction.json',prediction);dump(directory/'report.json',report)
    return prediction,report

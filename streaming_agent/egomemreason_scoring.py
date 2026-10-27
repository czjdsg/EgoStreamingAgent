"""Export actual answers and call the anonymous official EgoMemReason scorer.

No private answer keys or model/judge calls. A complete valid 500-question
submission is mandatory; pending, missing and ambiguous answers are never filled.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import httpx

SERVICE = 'https://ted412-egomemreason.hf.space'


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def canonical_letter(raw, options):
    """Only unambiguous letter/terminal-punctuation normalization, never guessing."""
    match=re.fullmatch(r'\s*([A-Ja-j])\s*[.。)]?\s*', raw or '')
    if not match:
        return None
    letter=match[1].upper()
    return letter if letter in options else None


def export(run_directory, output):
    root=Path(run_directory);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text())
    annotation=Path(manifest['egomemreason_annotations'])
    raw=annotation.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['egomemreason_annotation_sha256']
    rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    expected={int(r['example_id']):r for r in rows}
    assert len(expected)==500
    c=sqlite3.connect('file:'+str(root/'queue.sqlite')+'?mode=ro',uri=True)
    c.row_factory=sqlite3.Row
    jobs=[dict(row) for row in c.execute('SELECT worker,directory,state FROM jobs WHERE kind="recording"')
          if row['worker'].startswith('egomemreason_')]
    c.close()
    submission={};audit=[];sources=[];unusable=[];presented=set()
    for job in jobs:
        if not job['directory']:
            continue
        path=Path(job['directory'])/'predictions.json'
        if not path.exists():
            continue
        data=path.read_bytes();predictions=json.loads(data)
        sources.append({'path':str(path),'sha256':hashlib.sha256(data).hexdigest(),'worker':job['worker']})
        for prediction in predictions:
            ident=int(prediction['id'])
            if ident not in expected:
                raise ValueError('Unknown question identity in run')
            delivered=bool(prediction.get('deliveries'))
            if delivered or prediction.get('input_id') or prediction.get('status')!='pending':
                presented.add(ident)
            text=prediction.get('answer','')
            if not delivered:
                if text:
                    unusable.append({'example_id':ident,'reason':'No delivery evidence','raw_response':text})
                continue
            letter=canonical_letter(text,expected[ident]['options'])
            if not letter:
                unusable.append({'example_id':ident,'reason':'Ambiguous or invalid option response','raw_response':text})
                continue
            if ident in submission:
                raise ValueError('Duplicate question across recording sources')
            submission[ident]={'example_id':ident,'predicted_answer':letter}
            audit.append({'example_id':ident,'raw_response':text,'predicted_answer':letter,
                          'normalized':text!=letter,'recording_status':prediction['status'],
                          'source':str(path),'deliveries':prediction['deliveries']})
    missing=sorted(set(expected)-set(submission))
    payload=[submission[k] for k in sorted(submission)]
    dump(output/'submission.available.json',payload)
    dump(output/'export-audit.json',{'updated_at':now(),'run_directory':str(root),'annotation':str(annotation),
         'annotation_sha256':hashlib.sha256(raw).hexdigest(),'sources':sources,'answers':audit,'unusable':unusable})
    state={'updated_at':now(),'questions_total':500,'questions_presented':len(presented),
           'available_valid_predictions':len(payload),'missing_predictions':len(missing),
           'missing_example_ids':missing,'unusable_delivered_answers':len(unusable),
           'normalizations':sum(a['normalized'] for a in audit),'ready':not missing,
           'submission_path':str(output/'submission.available.json'),
           'submission_sha256':hashlib.sha256((output/'submission.available.json').read_bytes()).hexdigest(),
           'official_requires_full_500':True,'automatic_answer_filling':False}
    dump(output/'export-status.json',state)
    if state['ready']:
        dump(output/'submission.json',payload)
    return state


def call_score(submission, output, proxy):
    """Gradio 5 API with an explicitly scoped proxy; returns the actual Markdown."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    payload=Path(submission).read_bytes()
    transport=httpx.HTTPTransport(proxy=proxy,retries=3)
    with httpx.Client(transport=transport,trust_env=False,follow_redirects=True,
                      timeout=httpx.Timeout(120,connect=30)) as client:
        config=client.get(SERVICE+'/config');config.raise_for_status()
        assert config.json()['api_prefix']=='/gradio_api'
        upload=client.post(SERVICE+'/gradio_api/upload',
            files={'files':('submission.json',payload,'application/json')})
        upload.raise_for_status()
        paths=upload.json();assert isinstance(paths,list) and len(paths)==1
        call=client.post(SERVICE+'/gradio_api/call/score_only',json={'data':[{
            'path':paths[0],'orig_name':'submission.json','mime_type':'application/json',
            'meta':{'_type':'gradio.FileData'}}]})
        call.raise_for_status();event_id=call.json()['event_id']
        events=[];event=None;reply=None
        with client.stream('GET',SERVICE+'/gradio_api/call/score_only/'+event_id) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith('event:'):
                    event=line.split(':',1)[1].strip()
                elif line.startswith('data:'):
                    data=json.loads(line.split(':',1)[1].strip())
                    events.append({'event':event,'data':data})
                    if event=='complete':
                        reply=data[0];break
                    if event=='error':
                        raise RuntimeError('Official scoring API returned error: '+str(data))
        if not isinstance(reply,str):
            raise RuntimeError('Official scoring API did not return a completed result')
        result={'completed_at':now(),'service':SERVICE,'api':'/score_only','proxy':proxy,
                'submission_sha256':hashlib.sha256(payload).hexdigest(),
                'submitted_predictions':len(json.loads(payload)),
                'official_markdown':reply,'scored':'✅ **Scored.**' in reply,
                'validation_error':'Validation error' in reply,'events':events,
                'remote_model_calls':0,'public_leaderboard_submission':False}
        dump(output/'official-response.json',result)
        (output/'official-response.txt').write_text(reply+'\n')
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-directory',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--proxy', default=None, help='Optional explicit HTTP proxy for the official scorer')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--probe-partial',action='store_true',
                        help='One real partial submission to verify official validation, without invented answers')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    while True:
        if (output/'stop-requested.json').exists():
            return
        state=export(args.run_directory,output)
        state.update(service=SERVICE,proxy=args.proxy,remote_model_calls=0)
        if args.probe_partial:
            result=call_score(state['submission_path'],output/'connectivity-probe',args.proxy)
            print(json.dumps({k:result[k] for k in ['scored','validation_error','submitted_predictions']}))
            return
        if state['ready']:
            response_path=output/'official/official-response.json'
            if response_path.exists():
                previous=json.loads(response_path.read_text())
                if previous.get('scored') and previous.get('submission_sha256')==state['submission_sha256']:
                    return
            try:
                response=call_score(output/'submission.json',output/'official',args.proxy)
                state.update(phase='scored' if response['scored'] else 'official_response_requires_review',
                             official_response=str(output/'official/official-response.json'))
                dump(output/'status.json',state)
                # A returned validation/boot error needs review. Only transport
                # failures are automatically retried; never spam submissions.
                return
            except Exception as exc:
                state.update(phase='score_connection_retry',error=f'{type(exc).__name__}: {exc}')
                dump(output/'status.json',state)
                if not args.watch:
                    raise
        else:
            state['phase']='waiting_for_all_500_valid_predictions'
            dump(output/'status.json',state)
            if not args.watch:
                print(json.dumps({k:state[k] for k in ['phase','available_valid_predictions','missing_predictions','normalizations']}))
                return
        time.sleep(60)


if __name__=='__main__':
    main()

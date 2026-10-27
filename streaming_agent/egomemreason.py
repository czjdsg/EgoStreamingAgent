"""Public EgoMemReason questions on one causal, shared timeline per wearer.

Only question text and the complete, original options enter user turns. Capability
tags and private answer keys are not model inputs. Original EgoLife recordings
retain their gaps; frames are never synthesized for missing recording intervals.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .egolife import clock_ticks, make_plan
from .recording_eval import timed_questions


def query_tick(label):
    match = re.fullmatch(r'(DAY[1-7]),\s*(\d{2}):(\d{2}):(\d{2})', str(label))
    if not match:
        raise ValueError('Expected EgoMemReason query_time: DAYn, HH:MM:SS')
    return clock_ticks(match[1], ''.join(match.groups()[1:]) + '00')


def load_questions(path):
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = set()
    for row in rows:
        ident = str(row['example_id'])
        if ident in ids:
            raise ValueError('Duplicate EgoMemReason example_id')
        ids.add(ident)
        if not re.fullmatch(r'A[1-6]_[A-Z]+', row['identity']):
            raise ValueError('Invalid wearer identity')
        query_tick(row['query_time'])
        options = row['options']
        if (not isinstance(options, dict) or not 2 <= len(options) <= 10 or
                any(not re.fullmatch('[A-J]', k) or not isinstance(v, str) or not v.strip()
                    for k, v in options.items()) or not row['question'].strip()):
            raise ValueError('Missing or invalid question/options')
    return rows, hashlib.sha256(raw).hexdigest()


def make_recording(identity, rows, clips, *, revision=None, batch=8):
    selected = [row for row in rows if row['identity'] == identity]
    if not selected or not clips:
        raise ValueError('Need questions and source clips for this wearer')
    clips = sorted(clips, key=lambda c: (c['start_tick'], c['relative_path']))
    origin = clips[0]['start_tick']
    if len({c['start_tick'] for c in clips}) != len(clips):
        raise ValueError('Ambiguous source clip starts')
    questions = []
    for row in selected:
        tick = query_tick(row['query_time'])
        if tick < origin:
            raise ValueError('A question precedes the first original source clip')
        options = dict(row['options'])
        questions.append({'id': str(row['example_id']), 'video_time': (tick-origin)/20,
            'text': row['question'].strip() + '\n' + '\n'.join(f'{k}. {v}' for k,v in options.items()),
            'options': options, 'answer_format': 'mcq'})
    questions.sort(key=lambda q: (q['video_time'], int(q['id'])))
    end = max(query_tick(row['query_time']) for row in selected)
    clips = [c for c in clips if c['start_tick'] <= end]
    base = make_plan(clips, end, batch=batch)
    observations = timed_questions(base['observations'], questions)
    return {'id': identity, 'benchmark': 'EgoMemReason', 'source_recording': identity,
        'source': {'kind': 'egolife', 'clips': clips, 'origin_tick': origin,
                   'dataset_revision': revision},
        'questions': questions, 'observations': observations, 'plan_complete': True,
        'plan': {k:v for k,v in base.items() if k != 'observations'},
        'causal_policy': 'One original-video pass per wearer, questions admitted at query_time; no evidence annotations or captions.'}

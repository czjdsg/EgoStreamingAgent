"""Load unchanged official ESTP matching/metric functions without model-loading imports."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np


MATCH_FUNCTIONS = {'ceil_time_by_fps', 'list_user_query', 'parser_model_output', 'calculateResponseScore', 'evalSingleQA', 'evalMultiQA'}


def load_official(directory):
    directory = Path(directory)
    path = directory / 'evalate_singleQA.py'
    source = path.read_text()
    tree = ast.parse(source)
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in MATCH_FUNCTIONS) or
             (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EVALUATOR_PROMPT' for t in n.targets))]
    namespace = {'np': np, 'math': math, 'json': json, 're': re, 'tqdm': lambda values: values}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    assert MATCH_FUNCTIONS <= namespace.keys()
    for subset, filename in [('sq', 'eval.py'), ('cq', 'eval_cqa.py')]:
        path = directory / filename
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validScoreF1')
        env = {'np': np, 'BETA': 1}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), env)
        namespace['metric_' + subset] = env['validScoreF1']
        namespace['types_' + subset] = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'task2number' for t in n.targets))
    namespace['source_hashes'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.py')}
    return namespace


def decode_records(text):
    decoder, cursor, rows = json.JSONDecoder(), 0, []
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor == len(text):
            break
        value, cursor = decoder.raw_decode(text, cursor)
        rows.append(value)
    return rows


def evaluate_case(official, subset, item, annotation, utterances, judge, output=None):
    from types import SimpleNamespace
    row = copy.deepcopy(annotation)
    row['StreamingAgentKimi'] = [{'role': 'assistant', 'content': u['content'], 'time': u['time']} for u in utterances]
    data = {item['video_uid']: {item['clip_uid']: [row]}}
    args = SimpleNamespace(eval_model='StreamingAgentKimi', anticipation=1, latency=2)
    fn = official['evalSingleQA' if subset == 'sq' else 'evalMultiQA']
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'rows.json'
        fn(args, str(path), data, judge)
        text = path.read_text()
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text)
    return decode_records(text)


def aggregate(official, subset, rows):
    groups = {k: [] for k in official['types_' + subset]}
    flat = []
    for row in rows:
        matrix = (np.array(row['evaluator_output_text']) + np.array(row['evaluator_output_reponse'])) / 10
        with np.errstate(divide='ignore', invalid='ignore'):
            result = official['metric_' + subset](matrix)
        scores = [float(v) for v in result]
        if not all(math.isfinite(v) for v in scores):
            raise ValueError('Official metric produced a nonfinite result')
        groups[row['Task Type'].strip()].append(scores)
        flat.append(scores)
    per_type = {k: {'questions': len(v), 'estp_f1': (sum(x[0] for x in v) / len(v) * 100 if v else 0),
                    'recall': (sum(x[1] for x in v) / len(v) * 100 if v else 0), 'false_positives': sum(x[3] for x in v)} for k, v in groups.items()}
    summary = {'per_type': per_type, 'questions': len(flat), 'task_macro_estp_f1': sum(v['estp_f1'] for v in per_type.values()) / len(per_type),
               'question_micro_estp_f1': sum(x[0] for x in flat) / max(1, len(flat)) * 100,
               'matching_and_f1_function': 'unchanged official source', 'anticipation_seconds': 1, 'latency_seconds': 2}
    if subset == 'sq':
        # Preserve the released script's unusual >0 filtering for its group printouts.
        names = list(per_type)
        for group, keys in [('explicit', names[:8]), ('implicit', names[8:])]:
            values = [per_type[k]['estp_f1'] for k in keys]
            positive = [v for v in values if v > 0]
            summary[group + '_macro_including_zeros'] = sum(values) / len(values)
            summary[group + '_official_positive_only_average'] = sum(positive) / len(positive) if positive else 0
    return summary

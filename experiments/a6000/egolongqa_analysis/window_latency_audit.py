"""Measure wall-clock window stalls from the A6000 evaluation's original traces."""

from collections import Counter, defaultdict
import gzip
import json
from statistics import median
from sys import argv

from a6000_failure_audit import DEST, remote


SCAN = r"""
event_name = re.compile(rb'"event": "([^"]+)"')
mono = re.compile(rb'"monotonic": ([\d.]+)')
turn_id = re.compile(rb'"turn_id": "([^"]+)"')
names = {
    b'frame_observed', b'foreground_request', b'foreground_raw',
    b'foreground_turn_skipped', b'answer_ready', b'model_silent',
    b'memory_request', b'memory_raw', b'memory_protocol_error',
    b'memory_usage', b'context_rotated', b'session_started', b'user_input',
}


def event_time(line):
    match = mono.search(line[:256])
    if not match:
        raise ValueError('Trace event is missing its wall-clock timestamp')
    return float(match[1])


def scan_latency(i):
    result, directory = source(i)
    latency = {
        'id': i,
        'status': result['status'],
        'expected_rotations': result.get('memory', {}).get('rotations', 0),
        'inference_seconds': result.get('inference_seconds'),
        'rotations': [], 'batches': [],
    }
    trace = directory / 'trace/events.jsonl'
    if not trace.is_file():
        assert latency['expected_rotations'] == 0
        return latency

    review = {}
    batch = None
    foreground_batch = {}
    rotations, batches = latency['rotations'], latency['batches']
    with trace.open('rb') as handle:
        for line in handle:
            header = line[:256]
            match = event_name.search(header)
            if not match or (name := match[1]) not in names:
                continue
            t = event_time(line)
            turn = turn_id.search(header)
            ident = turn[1].decode() if turn else None
            if name == b'session_started':
                start = json.loads(line)
                latency['revision'] = start.get('runtime_revision', start.get('prompt_revision'))
                continue
            if name == b'user_input':
                latency['question_at'] = json.loads(line).get('video_time')
                continue
            if name == b'frame_observed':
                frame_event = json.loads(line)
                cutoff = frame_event['video_time']
                ftime = frame_event['frame']['video_time']
                if batch is None or cutoff != batch['video_time']:
                    batch = {'video_time': cutoff, 'first_frame': ftime, 'arrival': t, 'size': 0}
                    batches.append(batch)
                batch['arrival'] = t
                batch['size'] += 1
                continue
            if name == b'foreground_request':
                if ident not in foreground_batch and batch is not None and 'request' not in batch:
                    # The evaluator awaits each submitted batch's foreground settlement
                    # before submitting another batch. Subsequent same-cutoff turns are
                    # typically repair or tool-result turns, not the batch's first turn.
                    batch.update(request=t, turn=ident)
                    foreground_batch[ident] = batch
                continue
            if name in {b'foreground_raw', b'foreground_turn_skipped', b'answer_ready', b'model_silent'}:
                for_batch = foreground_batch.get(ident)
                if for_batch is not None:
                    for_batch['done'] = t
                continue
            if name == b'context_rotated':
                event = json.loads(line)
                writing = review.get(ident, {})
                calls = writing.get('attempts', [])
                rotations.append({
                    'turn': ident, 't': t, 'cutoff': event['previous_cutoff'],
                    'old_frame_count': event['before_frames'],
                    'status': ('committed' if event['semantic_coverage'] else 'failed') if calls else 'no_write_request',
                    'attempts': calls,
                })
                continue
            writing = review.setdefault(ident, {'attempts': []})
            calls = writing['attempts']
            if name == b'memory_request':
                calls.append({'request': t})
                continue
            if not calls:
                continue
            event = json.loads(line)
            attempt = calls[-1]
            if name == b'memory_raw':
                attempt.update(reply=t, model_seconds=event['elapsed_ms'] / 1000)
            elif name == b'memory_protocol_error':
                attempt['protocol_error_at'] = t
            elif name == b'memory_usage':
                usage = event.get('usage', {})
                attempt.update(prompt_tokens=usage.get('prompt_tokens'),
                               completion_tokens=usage.get('completion_tokens'),
                               cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))

    assert len(rotations) == latency['expected_rotations'], (i, len(rotations), latency['expected_rotations'])
    outcome = directory / 'report.json'
    if not outcome.is_file():
        outcome = directory / 'progress.json'
    if outcome.is_file():
        observations = {o['video_time']: o for o in json.loads(outcome.read_text()).get('observations', [])}
        for batch in batches:
            if o := observations.get(batch['video_time']):
                batch['elapsed'] = o['elapsed_seconds']
                assert batch['size'] == len(o['frame_ids']), (i, batch, len(o['frame_ids']))
    # Absolute monotonic timestamps share a single origin within each trace.
    return latency


status = json.loads((run / 'status.json').read_text())
with ThreadPoolExecutor(max_workers=4) as pool:
    cases = list(pool.map(scan_latency, range(status['total'])))
payload = {'run': run.name, 'revision': status['revision'], 'cases': cases}
sys.stdout.buffer.write(gzip.compress(json.dumps(payload, separators=(',', ':')).encode()))
"""


def percentile(values, q):
    ordered = sorted(values)
    at = (len(ordered) - 1) * q
    position = int(at)
    return ordered[position] + (at - position) * (ordered[min(position+1, len(ordered)-1)] - ordered[position])


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {name: round(value, 4) for name, value in {
        'n': len(values), 'mean': sum(values) / len(values), 'p50': median(values),
        'p90': percentile(values, .90), 'p95': percentile(values, .95),
        'max': max(values), 'sum': sum(values),
    }.items()}


def summarize(payload):
    from bisect import bisect_right

    rotations, regular, first, inference, per_case, paired_ratios = [], [], [], [], [], []
    for case in payload['cases']:
        batches = case['batches']
        cuts = [batch['first_frame'] for batch in batches]
        assert cuts == sorted(cuts), case['id']
        used = set()
        local_rotations = []
        for w in case['rotations']:
            index = bisect_right(cuts, w['cutoff'])
            following = batches[index] if index < len(batches) else None
            attempts = w['attempts']
            model_time = [a.get('model_seconds') for a in attempts]
            latest_reply = attempts[-1].get('reply') if attempts else None
            row = {'case': case['id'], 'turn': w['turn'], 'cutoff': w['cutoff'],
                   'status': w['status'], 'attempts': len(attempts),
                   'write_lifecycle': w['t'] - attempts[0]['request'] if attempts else None,
                   'model_seconds': sum(model_time) if model_time and None not in model_time else None,
                   'first_model_seconds': model_time[0] if model_time else None,
                   'prompt_tokens': attempts[0].get('prompt_tokens') if attempts else None,
                   'stall': None, 'next_request_wait': None, 'rollover_batch_elapsed': None,
                   'tail_after_model': None, 'overlap': None}
            if following is not None:
                used.add(index)
                row['next_batch_video_time'] = following['video_time']
            if following and 'request' in following:
                assert following['request'] >= w['t'], (case['id'], w, following)
                row['stall'] = max(0., w['t'] - following['arrival'])
                row['next_request_wait'] = following['request'] - following['arrival']
                row['rollover_batch_elapsed'] = following.get('elapsed')
                row['rotation_to_request'] = following['request'] - max(w['t'], following['arrival'])
                if attempts:
                    row['overlap'] = max(0., min(w['t'], following['arrival']) - attempts[0]['request'])
                if latest_reply and latest_reply >= following['arrival'] and w['status'] == 'committed':
                    row['tail_after_model'] = w['t'] - latest_reply
            local_rotations.append(row)
        rotations.extend(local_rotations)
        rows = []
        for j, b in enumerate(batches):
            if not (b['size'] == 8 and 'request' in b and b['video_time'] < case.get('question_at', float('inf'))):
                continue
            stats = {'dispatch': b['request'] - b['arrival'], 'elapsed': b.get('elapsed'),
                     'request_to_done': b['done'] - b['request'] if 'done' in b else None}
            if j == 0:
                first.append(stats)
            elif j not in used:
                rows.append(stats)
        regular.extend(rows)
        inferred = case['inference_seconds']
        if isinstance(inferred, (float, int)) and inferred > 0:
            inference.append(inferred)
        delays = [w['stall'] for w in local_rotations if w['stall'] is not None]
        if delays:
            total_delay = sum(delays)
            per_case.append(total_delay)
            if case['status'] == 'completed' and isinstance(inferred, (float, int)) and inferred > 0:
                paired_ratios.append(total_delay / inferred)

    by_outcome = defaultdict(list)
    for row in rotations:
        by_outcome[row['status'], row['attempts']].append(row)
    summary = {
        'run': payload['run'], 'revision': payload['revision'], 'cases': len(payload['cases']),
        'rotations': len(rotations),
        'timing_units': 'wall-clock seconds',
        'stall_definition': 'Time from the last frame arriving in the first camera batch after the old window to context_rotated, clipped at zero.',
        'trace_revisions': dict(Counter(case.get('revision', 'missing') for case in payload['cases'])),
        'metrics': {k: distribution(w.get(k) for w in rotations) for k in
                    ('write_lifecycle', 'model_seconds', 'first_model_seconds', 'prompt_tokens', 'stall',
                     'next_request_wait', 'rollover_batch_elapsed', 'rotation_to_request', 'tail_after_model', 'overlap')},
        'by_status_and_attempts': [
            {'status': status, 'attempts': calls, 'windows': len(rows),
             'stall': distribution(w['stall'] for w in rows),
             'write_lifecycle': distribution(w['write_lifecycle'] for w in rows),
             'rollover_batch_elapsed': distribution(w['rollover_batch_elapsed'] for w in rows)}
            for (status, calls), rows in sorted(by_outcome.items())
        ],
        'ordinary_batches': {field: distribution(b[field] for b in regular)
                             for field in ('dispatch', 'elapsed', 'request_to_done')},
        'initial_batches': {field: distribution(b[field] for b in first)
                             for field in ('dispatch', 'elapsed', 'request_to_done')},
        'total_stall_per_case': distribution(per_case),
        'inference_per_case': distribution(inference),
        'fraction_inference_spent_waiting_per_completed_case': distribution(paired_ratios),
        'threshold_counts': {str(s): sum(w['stall'] is not None and w['stall'] >= s for w in rotations)
                             for s in (1, 5, 10, 30, 60, 120, 300)},
        'example_EGO_214': [w for w in rotations if w['case'] == 214],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (DEST / 'window-latency-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with gzip.open(DEST / 'window-latency-records.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(rotations, stream, ensure_ascii=False, separators=(',', ':'))


if __name__ == '__main__':
    raw_path = DEST / 'window-latency-events.json.gz'
    if '--reuse' in argv:
        blob = raw_path.read_bytes()
    else:
        blob = remote(SCAN, {})
        raw_path.write_bytes(blob)
    summarize(json.loads(gzip.decompress(blob)))

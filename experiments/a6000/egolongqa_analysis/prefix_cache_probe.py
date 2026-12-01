"""Replay one historical window on an idle replica and measure per-request vLLM deltas."""

import json
import subprocess

from a6000_failure_audit import BASE, DEST
from originals import SSH


PROBE = r"""
import base64
import secrets
import time
from urllib.request import ProxyHandler, Request, build_opener

case, directory = source(183)
port = int(case['port'])
assert port in (18136, 18137, 18138)
opener = build_opener(ProxyHandler({}))
url = f'http://127.0.0.1:{port}'
trace = directory / 'trace/events.jsonl'
wanted = {'r15', 'r16', 'm1'}
requests = {}
with trace.open('rb') as stream:
    for line in stream:
        if b'"event": "http_request"' not in line[:180]:
            continue
        e = json.loads(line)
        turn = e.get('turn_id')
        if turn in wanted and e.get('module') in {'foreground', 'memory'}:
            requests.setdefault(turn, e['request'])
            if wanted == set(requests):
                break
assert wanted == set(requests)
assert {r['model'] for r in requests.values()} == {'qwen3.8-27b'}
assert requests['r15']['messages'] == requests['m1']['messages'][:len(requests['r15']['messages'])]
assert requests['r16']['messages'][:-1] == requests['m1']['messages'][:-1]

images = {}
for body in requests.values():
    for msg in body['messages']:
        content = msg.get('content')
        if not isinstance(content, list):
            continue
        for piece in content:
            if piece.get('type') != 'image_url':
                continue
            desc = piece['image_url']['url']
            if isinstance(desc, str) and desc.startswith('data:image/'):
                continue
            assert isinstance(desc, dict), type(desc)
            sha = desc['sha256']
            assert re.fullmatch('[0-9a-f]{64}', sha) and desc['asset'] == 'assets/' + sha
            if sha not in images:
                mime = desc.get('mime_type', 'image/jpeg')
                assert mime in ('image/jpeg', 'image/png', 'image/webp')
                payload = (directory / 'trace' / desc['asset']).read_bytes()
                images[sha] = f'data:{mime};base64,' + base64.b64encode(payload).decode('ascii')
            piece['image_url']['url'] = images[sha]


def metrics():
    result = Counter()
    with opener.open(url + '/metrics', timeout=5) as response:
        for row in response.read().decode().splitlines():
            match = re.fullmatch(r'(?:vllm:)?([a-zA-Z0-9_]+)(?:\{[^}]*\})? ([0-9eE.+-]+)', row)
            if match:
                result[match[1]] += float(match[2])
    return result


def idle(values):
    return (values['num_requests_running'] == 0
            and values['num_requests_waiting'] == 0)


def measure(label, original, salt, tokens):
    body = {**original, 'cache_salt': salt, 'max_tokens': tokens, 'stream': False}
    outgoing = Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                       headers={'Content-Type': 'application/json'})
    before = metrics()
    assert idle(before) and before['request_prefill_time_seconds_count'] > 0, 'Replica is busy or metrics unavailable'
    start = time.monotonic()
    with opener.open(outgoing, timeout=125) as response:
        completion = json.load(response)
    elapsed = time.monotonic() - start
    after = metrics()
    phase = ('request_prefill_time_seconds', 'request_decode_time_seconds',
             'request_queue_time_seconds', 'time_to_first_token_seconds', 'request_inference_time_seconds')
    counts = {m: after[m + '_count'] - before[m + '_count'] for m in phase}
    assert idle(after) and set(counts.values()) == {1}, ('Counters contain another request', counts)
    usage = completion['usage']
    result = {
        'request': label, 'prompt_tokens': usage['prompt_tokens'],
        'completion_tokens': usage['completion_tokens'],
        'cached_prompt_tokens': int(after['prompt_tokens_cached_total'] - before['prompt_tokens_cached_total']),
        'prefix_hit_tokens': int(after['prefix_cache_hits_total'] - before['prefix_cache_hits_total']),
        'prefill_kv_computed_tokens': int(after['request_prefill_kv_computed_tokens_sum'] - before['request_prefill_kv_computed_tokens_sum'])
            if 'request_prefill_kv_computed_tokens_sum' in before else None,
        'finish': completion['choices'][0]['finish_reason'],
        'http_wall_seconds': round(elapsed, 4),
        **{m: round(after[m + '_sum'] - before[m + '_sum'], 4) for m in phase},
        'sample_counts': counts,
    }
    print(json.dumps(result), flush=True)


state = metrics()
assert idle(state) and state['prefix_cache_queries_total'] > 0
print(json.dumps({'case': 183, 'ordinary_prefix': 'r15', 'memory': 'm1', 'replica': port,
                  'process_started_at': state['process_start_time_seconds'],
                  'historical_suffix': 'memory instructions and final frame batch',
                  'distinct_images': len(images)}), flush=True)
warm_salt = secrets.token_hex(16)
measure('memory_cold_one_token', requests['m1'], secrets.token_hex(16), 1)
measure('ordinary_prefix_one_token', requests['r15'], warm_salt, 1)
measure('memory_after_ordinary_prefix', requests['m1'], warm_salt, 768)
"""


if __name__ == '__main__':
    command = SSH + [
        '/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python -B -u -',
    ]
    output = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        process.stdin.write((BASE + PROBE).encode('utf-8'))
        process.stdin.close()
        for line in process.stdout:
            row = json.loads(line)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            output.append(row)
        result = process.wait()
    if result:
        raise SystemExit(result)
    assert len(output) == 4
    (DEST / 'prefix-cache-probe.json').write_text(json.dumps(output, indent=2), encoding='utf-8')

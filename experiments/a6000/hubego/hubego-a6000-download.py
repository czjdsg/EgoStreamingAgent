"""Fetch the selected HubEgo clips on A6000 using the authorized Hub access."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote, urljoin, urlsplit

import httpx


ORIGIN = 'https://huggingface.co'
REPO = ORIGIN + '/datasets/HubLabs/HubEgo-100K/resolve/'


def emit(event, **fields):
    print(json.dumps({'event': event, **fields}), flush=True)


def hub_url(url):
    fields = urlsplit(url)
    host = fields.hostname or ''
    return (fields.scheme == 'https' and not fields.username and not fields.password and not fields.port
            and (host == 'huggingface.co' or host.endswith(('.huggingface.co', '.hf.co'))))


def check_mp4(path, expected):
    if path.stat().st_size != expected:
        raise ValueError('download size differs from the release catalog')
    with path.open('rb') as stream:
        if stream.read(8)[4:] != b'ftyp':
            raise ValueError('Hugging Face response is not an MP4')


def transfer(client, entry, revision, token, directory, signed):
    video = entry['video']
    remote = entry['video_path']
    if not re.fullmatch(r'HE-[0-9]+', video) or not re.fullmatch(r'videos/observation\.images\.main/[A-Za-z0-9/_-]+\.mp4', remote):
        raise ValueError('unexpected path in the episode catalog')
    size = entry['video_bytes']
    final = directory / f'{video}.mp4'
    if final.exists():
        check_mp4(final, size)
        return video, size
    partial = final.with_suffix('.part')
    origin = signed[video] if signed else REPO + revision + '/mono/' + quote(remote, safe='/')

    def fetch():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError('partial file exceeds the expected video size')
        if offset == size:
            return
        url = origin
        for _ in range(6):
            if not hub_url(url):
                raise RuntimeError('Hugging Face returned an unexpected storage origin')
            headers = {'Accept-Encoding': 'identity'}
            if token and urlsplit(url).netloc == 'huggingface.co':
                headers['Authorization'] = 'Bearer ' + token
            if offset:
                headers['Range'] = f'bytes={offset}-'
            with client.stream('GET', url, headers=headers) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers['location'])
                    continue
                if response.status_code not in (200, 206):
                    raise RuntimeError(f'HTTP {response.status_code} from {urlsplit(url).hostname}')
                if response.status_code == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('content-range', ''))
                    if not match or int(match[1]) != offset or int(match[3]) != size:
                        raise ValueError('download range does not match the episode catalog')
                else:
                    offset = 0
                with partial.open('ab' if offset else 'wb') as stream:
                    for chunk in response.iter_raw(chunk_size=1024 * 1024):
                        if offset + len(chunk) > size:
                            raise ValueError('remote response exceeds the catalog size')
                        stream.write(chunk)
                        offset += len(chunk)
                if offset != size:
                    raise RuntimeError('download response ended before the complete video')
                return
        raise RuntimeError('too many redirects from Hugging Face')

    for attempt in range(1, 5):
        try:
            fetch()
            check_mp4(partial, size)
            partial.replace(final)
            return video, size
        except (httpx.HTTPError, RuntimeError) as error:
            detail = type(error).__name__ if isinstance(error, httpx.HTTPError) else str(error)
            if attempt == 4:
                raise RuntimeError(f'{video}: {detail}') from None
            emit('download_retry', video=video, attempt=attempt, reason=detail)
            time.sleep(attempt * 2)


def download(root, token, signed):
    plan = json.loads((root / 'hubego-plan.json').read_text())
    revision = plan['revision']
    if not re.fullmatch(r'[a-f0-9]{40}', revision):
        raise ValueError('expected a pinned Hub revision')
    clips = [clip for days in plan['people'].values() for group in days.values() for clip in group]
    if len({clip['video'] for clip in clips}) != len(clips):
        raise ValueError('the video list contains duplicate entries')
    if signed and (set(signed) != {clip['video'] for clip in clips} or not all(hub_url(value) for value in signed.values())):
        raise ValueError('official storage URLs do not cover the selected source set')
    videos = root / 'videos'
    videos.mkdir(exist_ok=True)
    total = sum(clip['video_bytes'] for clip in clips)
    emit('download_started', videos=len(clips), bytes=total, direct=True)
    done = 0
    errors = []
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(90, connect=15)) as client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = {pool.submit(transfer, client, clip, revision, token, videos, signed): clip['video'] for clip in clips}
            for task in as_completed(tasks):
                try:
                    clip, size = task.result()
                except (ValueError, RuntimeError) as error:
                    emit('download_failed', video=tasks[task], reason=str(error))
                    errors.append(tasks[task])
                    continue
                done += size
                emit('download_complete', video=clip, bytes=size, total_completed_bytes=done, total_bytes=total)
    if errors:
        return 1
    report = root / 'download-report.json'
    stage = report.with_suffix('.tmp')
    stage.write_text(json.dumps({'videos':len(clips),'bytes':done,'revision':revision}) + '\n')
    stage.replace(report)
    emit('all_videos_downloaded', videos=len(clips), bytes=done)
    return 0


if __name__ == '__main__':
    run = Path(sys.argv[1]).resolve()
    content = sys.stdin.readline().strip()
    using_signed_urls = len(sys.argv) == 3 and sys.argv[2] == 'signed'
    if not using_signed_urls and not re.fullmatch(r'hf_[A-Za-z0-9]{20,200}', content):
        raise ValueError('expected permitted Hub access on stdin')
    authorization, signed_urls = ('', json.loads(content)) if using_signed_urls else (content, {})
    with (run / 'download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raise SystemExit(download(run, authorization, signed_urls))

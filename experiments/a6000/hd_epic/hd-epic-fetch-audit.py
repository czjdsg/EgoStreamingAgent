"""Retrieve Codex input texts, visible operations, patches and referenced images."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile


REMOTE = r'''
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
import tarfile

import cv2

def add_bytes(pack,name,data):
    member=tarfile.TarInfo(name)
    member.size=len(data)
    pack.addfile(member,BytesIO(data))

def sampled_bytes(pixels):
    height,width=pixels.shape[:2]
    scale=min(1.0, math.sqrt(262144/(height*width)))
    sample=cv2.resize(pixels,(round(width*scale),round(height*scale))) if scale<1 else pixels
    ok,jpg=cv2.imencode('.jpg',sample,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:
        raise ValueError('Could not verify the sampled image')
    return jpg.tobytes()

def native_evidence(pack, refs):
    cv2.setNumThreads(2)
    grouped=defaultdict(list)
    for ident,digest in refs.items():
        video,index=re.fullmatch(r'(P07-[0-9]{8}-[0-9]{6})-f([0-9]+)',ident).groups()
        grouped[video].append((int(index),ident,digest))
    manifest={}
    for video,frames in sorted(grouped.items()):
        path=Path('/mnt/lc_share/czj/benchmarks/HD-EPIC/video/P07')/(video+'.mp4')
        capture=cv2.VideoCapture(str(path))
        try:
            retry=[]
            def save(row,pixels):
                index,ident,digest=row
                if sha256(sampled_bytes(pixels)).hexdigest()!=digest:
                    return False
                ok,png=cv2.imencode('.png',pixels,[cv2.IMWRITE_PNG_COMPRESSION,3])
                if not ok:
                    return False
                data=png.tobytes()
                name=ident+'.png'
                add_bytes(pack,'original-frames/'+name,data)
                manifest[ident]={'file':name,'source':path.name,'frame_index':index,
                                 'sample_sha256':digest,'png_sha256':sha256(data).hexdigest(),
                                 'resolution':list(pixels.shape[1::-1])}
                return True
            for row in sorted(frames):
                capture.set(cv2.CAP_PROP_POS_FRAMES,row[0])
                ok,pixels=capture.read()
                if not ok or not save(row,pixels):
                    retry.append(row)
            if retry:
                capture.set(cv2.CAP_PROP_POS_FRAMES,0)
                cursor=0
                for row in retry:
                    while cursor<=row[0] and capture.grab():
                        cursor+=1
                    ok,pixels=capture.retrieve()
                    if cursor!=row[0]+1 or not ok or not save(row,pixels):
                        manifest[row[1]]={'error':'could_not_recreate_sample_checksum','sample_sha256':row[2]}
        finally:
            capture.release()
    add_bytes(pack,'original-frames/manifest.json',(json.dumps(manifest,indent=2)+chr(10)).encode())

run = Path(sys.argv[1]).resolve()
root = run / 'profile-audit'
summary = json.loads((root/'summary.json').read_text())
assert [row['day'] for row in summary['days']] == ['2024-05-29','2024-05-30','2024-05-31']
profile = Path(summary['profile']).resolve()
assert profile.is_relative_to((root/'rollup/profiles').resolve())
images = {}
refs = {}
with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz', dereference=True) as pack:
    pack.add(root/'summary.json', arcname='summary.json')
    pack.add(run/'source-plan.json', arcname='source-plan.json')
    pack.add(profile, arcname='profile.md')
    for row in summary['days']:
        day = row['day']
        published = root/day
        logged = Path(row['files']).resolve()
        assert logged.parent == published and re.fullmatch(r'attempt-[0-9]+', logged.name)
        inputs = logged/'inputs'
        manifest = json.loads((inputs/'recording.json').read_text())
        fields = ['recording.json','prior_profile.json','frame_index.jsonl','prior_frame_index.jsonl',
                  *manifest['memory_files'], *manifest['observation_files']]
        for name in ['prompt.txt','patch.schema.json','profile-patch.json','usage.json','visible-events.jsonl']:
            pack.add(logged/name, arcname=day+'/'+name)
        for name in ['profile.md','state.json','result.json']:
            pack.add(published/name, arcname=day+'/'+name)
        for field in fields:
            path = (inputs/field).resolve()
            assert path.is_relative_to(inputs) and path.is_file()
            pack.add(path, arcname=day+'/inputs/'+field)
        state = json.loads((published/'state.json').read_text())
        for frame in state['frames'].values():
            digest, mime = frame['sha256'],frame['mime_type']
            assert re.fullmatch(r'[0-9a-f]{64}', digest) and mime in {'image/jpeg','image/jpg'}
            path = profile.parent/'evidence'/(digest+'.jpg')
            images[digest] = path
            refs[frame['frame_id']] = digest
    for digest,path in sorted(images.items()):
        assert sha256(path.read_bytes()).hexdigest() == digest
        pack.add(path, arcname='evidence/'+path.name)
    native_evidence(pack,refs)
'''


def fetch(run, output):
    if not re.fullmatch(r'/mnt/lc_share/czj/runs/hd-epic-p07-full27b-[a-zA-Z0-9_]+', run):
        raise ValueError('Unexpected A6000 run directory')
    py = '/mnt/lc_share/czj/streaming-video-repro/envs/joyai/bin/python'
    command = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12',
               '-o','ConnectionAttempts=1','A6000',py+' -B -c '+shlex.quote(REMOTE)+' '+run]
    output.mkdir(parents=True,exist_ok=True)
    count = 0
    with tempfile.TemporaryFile(dir=output.parent) as download:
        result = subprocess.run(command,stdout=download,stderr=subprocess.PIPE,timeout=1800)
        if result.returncode:
            sys.stderr.write(result.stderr.decode(errors='replace'))
            raise SystemExit(result.returncode)
        download.seek(0)
        with tarfile.open(fileobj=download,mode='r:gz') as pack:
            for member in pack:
                relative = PurePosixPath(member.name)
                assert member.isfile() and not relative.is_absolute() and '..' not in relative.parts
                dest = output.joinpath(*relative.parts).resolve()
                assert dest.is_relative_to(output.resolve())
                data = pack.extractfile(member).read()
                if relative.parts[0] == 'evidence':
                    assert sha256(data).hexdigest() == relative.stem
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.is_file():
                    assert dest.read_bytes() == data
                else:
                    dest.write_bytes(data)
                count += 1
    native = json.loads((output/'original-frames/manifest.json').read_text(encoding='utf-8'))
    for row in native.values():
        if 'file' not in row:
            continue
        path = output/'original-frames'/Path(row['file']).name
        assert sha256(path.read_bytes()).hexdigest() == row['png_sha256']
    print(json.dumps({'directory':str(output.resolve()),'files':count,
                      'native_frames':sum('file' in row for row in native.values()),
                      'unverified_native_frames':sum('error' in row for row in native.values())}, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    fetch(args.run,args.output)

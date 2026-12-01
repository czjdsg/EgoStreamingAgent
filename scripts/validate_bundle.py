"""Validate the publishable source bundle, not local datasets or model quality."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from streaming_agent.agent_protocol import PROTOCOL_VERSION,PROMPT_REVISION,model_contract
from streaming_agent.window_memory import writer_contract
from streaming_agent.pi_delegate import BRIDGE, SDK_VERSION


def main():
    tracked=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT)
    paths=sorted(set(x for x in tracked.decode().split('\0') if x))
    assert paths,'No source files to inspect'
    private=re.compile(r'-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----|\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}|\bsk-[A-Za-z0-9_-]{32,}')
    total=0
    for name in paths:
        p=ROOT/name
        assert p.is_file() and not p.is_symlink(),f'Unexpected non-regular tracked file: {name}'
        assert p.stat().st_size<2*1024**2,f'Unexpected large file: {name}'
        assert not set(p.relative_to(ROOT).parts)&{'runs','outputs','models','__pycache__','.venv','node_modules','delegates'},name
        assert not name.endswith(('.local.json','.sqlite','.sqlite3','.mp4','.wav','.flac','.safetensors','.pem','.key')),name
        if name.startswith('data/'):
            assert p.name in {'README.md','datasets.json'} or p.name.endswith('.sources.example.json'),name
        text=p.read_text()
        assert not private.search(text),f'Possible private credential in {name}'
        assert not re.search(r'/(?:data[0-9]+|home)/[A-Za-z0-9_-]+/',text),f'Machine-specific path in {name}'
        total+=p.stat().st_size
    normal=model_contract({'features':{'hierarchical_memory':True,'activity_memory':True,'window_memory':True},
        'enabled_tools':['memory_retrieve','memory_browse','memory_inspect','image_crop','read_result','delegate','profile_search']})[1]
    assert 'memory' not in normal['properties']
    writer=writer_contract()[1]
    assert set(writer['properties'])=={'records'} and writer['required']==['records']
    assert json.loads((ROOT/'streaming_agent/schemas/foreground.schema.json').read_text())==normal
    assert json.loads((ROOT/'streaming_agent/schemas/foreground.memory-update.schema.json').read_text())==writer
    assert BRIDGE.is_file()
    pi=json.loads((BRIDGE.parent/'package.json').read_text())
    lock=json.loads((BRIDGE.parent/'package-lock.json').read_text())
    assert pi['dependencies']['@earendil-works/pi-coding-agent']==SDK_VERSION
    assert lock['packages']['node_modules/@earendil-works/pi-coding-agent']['version']==SDK_VERSION
    catalog=json.loads((ROOT/'data/datasets.json').read_text())['datasets']
    assert len({x['id'] for x in catalog})==len(catalog)
    assert all(not x['media_included_in_git'] and not x['labels_included_in_git'] for x in catalog)
    print(json.dumps({'ok':True,'files':len(paths),'source_bytes':total,'protocol':PROTOCOL_VERSION,
        'prompt_revision':PROMPT_REVISION,'dataset_entries':len(catalog),'raw_data_included':False}))


if __name__=='__main__':main()

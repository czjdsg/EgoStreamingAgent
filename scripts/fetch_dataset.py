"""Inspect explicitly selected Hub files before downloading; no bulk default."""
from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List metadata without network access')
    parser.add_argument('--dataset')
    parser.add_argument('--files', action='append', help='Explicit repository path or glob; repeatable')
    parser.add_argument('--revision', help='Override the audited immutable revision')
    parser.add_argument('--download', action='store_true', help='Without this flag, only preview selected files')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-bytes', type=int, default=128*1024**2)
    args=parser.parse_args()
    entries=json.loads((ROOT/'data/datasets.json').read_text())['datasets']
    if args.list:
        for item in entries:
            print(f"{item['id']:24} {item['role']:24} {item['title']}")
        return
    item=next((x for x in entries if x['id']==args.dataset),None)
    if item is None:parser.error('Select a --dataset from --list')
    if not item['downloadable_via_helper']:
        parser.error('No verified Hub dataset handle for this entry; use its official source URLs in data/datasets.json')
    if args.download and not args.files:parser.error('Downloads require at least one explicit --files path or glob')
    if args.max_bytes<=0:parser.error('--max-bytes must be positive')
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        parser.error("Install the optional helper: python -m pip install -e '.[datasets]'")
    api=HfApi();revision=args.revision or item.get('revision') or 'main'
    chosen=[]
    for entry in api.list_repo_tree(item['repo_id'],repo_type=item['repo_type'],revision=revision,recursive=True):
        if not hasattr(entry,'size'):continue
        name=entry.path
        allowed=item.get('allowed_prefixes')
        if allowed and not any(name.startswith(prefix) for prefix in allowed):continue
        if args.files and not any(fnmatch.fnmatchcase(name,p) for p in args.files):continue
        chosen.append((name,entry.size))
    if not chosen:parser.error('No files matched; no download performed')
    total=sum(size for _,size in chosen)
    print(json.dumps({'dataset':item['id'],'repo_id':item['repo_id'],'repo_type':item['repo_type'],
        'revision':revision,'files':[{'path':n,'bytes':s} for n,s in chosen],
        'total_bytes':total,'download_requested':args.download},ensure_ascii=False,indent=2))
    if not args.download:return
    if total>args.max_bytes:parser.error(f'Selected {total} bytes exceeds budget {args.max_bytes}; narrow --files or explicitly raise --max-bytes')
    destination=(args.output or ROOT/'data'/item['id']).expanduser().resolve()
    if destination==ROOT:parser.error('Choose a dedicated data directory, not the repository root')
    destination.mkdir(parents=True,exist_ok=True)
    for name,_ in chosen:
        path=hf_hub_download(item['repo_id'],filename=name,repo_type=item['repo_type'],revision=revision,local_dir=destination)
        print(path)


if __name__=='__main__':main()

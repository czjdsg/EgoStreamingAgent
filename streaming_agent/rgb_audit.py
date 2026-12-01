"""Render real benchmark RGB admission decisions for manual visual inspection.

Manifest clips use either {kind:ipi,directory,start,end} or
{kind:cache,root,manifest}. Selection sees RGB/timestamps only, never annotations.
No language-model service, GPU or benchmark score is used by this audit.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import html
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .rgb_filter import RGBFilterConfig, RGBFrameFilter
from .types import Frame


def frames(clip):
    if clip['kind']=='ipi':
        from .ipibench import load_frame
        for timestamp in range(clip['start'],clip['end']+1):
            yield load_frame(clip['directory'],timestamp,clip['start']),timestamp
    elif clip['kind']=='cache':
        from .wearable import load_frames
        root=Path(clip['root'])
        for row in json.loads(Path(clip['manifest']).read_text()):
            yield load_frames(root,[row])[0],row['source_time']
    elif clip['kind']=='video':
        import cv2
        cap=cv2.VideoCapture(clip['source_video'])
        try:
            fps=cap.get(cv2.CAP_PROP_FPS);rate=clip['fps']
            if fps<=0 or rate<=0 or rate>fps:raise ValueError('Invalid video sampling rate')
            start=float(clip.get('start',0));end=float(clip['end'])
            index=math.floor(start*fps+1e-9)-1
            cap.set(cv2.CAP_PROP_POS_FRAMES,index+1)
            for k in range(math.ceil(start*rate),math.ceil(end*rate)):
                target=math.floor(k/rate*fps+1e-9)
                while index<target:
                    if not cap.grab():raise ValueError('Video ended before requested audit interval')
                    index+=1
                ok,image=cap.retrieve()
                if not ok:raise ValueError('Cannot decode audit frame')
                h,w=image.shape[:2];scale=min(1.,math.sqrt(262144/(h*w)))
                if scale<1:image=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
                ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])
                if not ok:raise ValueError('Cannot encode audit input')
                yield Frame(f'f{index}',index/fps,'data:image/jpeg;base64,'+base64.b64encode(encoded).decode(),index),index/fps
        finally:cap.release()
    else:
        raise ValueError('Unknown audit source')


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def pair_sheet(root,items,path,title):
    font=ImageFont.truetype('DejaVuSans.ttf',16)
    small=ImageFont.truetype('DejaVuSans.ttf',13)
    width,height=1200,48+len(items)*278
    sheet=Image.new('RGB',(width,height),'#14171c');draw=ImageDraw.Draw(sheet)
    draw.text((12,10),title,fill='white',font=font)
    for n,(clip,row,reference) in enumerate(items):
        y=48+n*278
        left=Image.open(root/reference['image']).convert('RGB')
        right=Image.open(root/row['image']).convert('RGB')
        labels=[f"REFERENCE t={reference['source_time']:.2f}s",f"CANDIDATE t={row['source_time']:.2f}s"]
        for x,image,label in zip((0,400),(left,right),labels):
            thumb=ImageOps.contain(image,(392,222))
            sheet.paste(thumb,(x+(392-thumb.width)//2,y+24))
            draw.text((x+8,y+3),label,fill='white',font=small)
        # High-resolution local comparison: choose the most changed 8x8 tile.
        if left.size==right.size:
            a,b=np.asarray(left,dtype=np.int16),np.asarray(right,dtype=np.int16)
            delta=np.max(np.abs(a-b),axis=2)
            h,w=delta.shape
            padded=np.pad(delta,((0,(-h)%8),(0,(-w)%8)),mode='edge')
            tiles=padded.reshape(padded.shape[0]//8,8,padded.shape[1]//8,8).mean(axis=(1,3))
            iy,ix=np.unravel_index(tiles.argmax(),tiles.shape)
            x0=max(0,min(w-64,ix*8-28));y0=max(0,min(h-64,iy*8-28))
            crops=[image.crop((x0,y0,min(w,x0+64),min(h,y0+64))).resize((188,188)) for image in (left,right)]
            for x,image in zip((808,1004),crops):sheet.paste(image,(x,y+35))
            draw.text((808,y+5),'LOCAL REF | CANDIDATE',fill='white',font=small)
        label=f"{clip['id']}  {row['reason']} | naive={'KEEP' if row['naive_keep'] else 'DROP'}"
        draw.text((8,y+248),label,fill='#ffcd70',font=small)
    sheet.save(path)


PAGE='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RGB 筛帧人工检查</title>
<style>body{background:#10151c;color:#e7eef8;font:16px system-ui;margin:24px}button,select,input{font:inherit}select{max-width:94vw} .pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{width:100%;max-height:64vh;object-fit:contain;background:#000}pre{white-space:pre-wrap}#timeline button{margin:2px;padding:6px;border:0;border-radius:4px}.keep{background:#26735b;color:white}.drop{background:#a94739;color:white}a{color:#8fc7ff}</style>
<h1>RGB 输入筛选：真实 benchmark 人工检查</h1><p id="baseline"></p><p>左侧为本次采样基线的原始输入；右侧为当前时刻之前最近保留的图像（仅用于可视化停留效果，实际模型不会被重复送入该图）。红色表示省略该时刻图像，时间与决策机会继续推进。</p>
<select id="clip"></select> <button id="play">播放 / 暂停</button> <button id="next">下一被过滤帧</button>
<label><input id="naive" type="checkbox">全图平均差分对照（无局部保护，非部署配置）</label>
<p id="query"></p><input id="slider" type="range" style="width:95%"><p id="info"></p>
<div class="pair"><div><p id="l"></p><img id="original"></div><div><p id="r"></p><img id="selected"></div></div>
<p>点击图片可在新窗口看输入原图。请重点检查文字、手指、小物体、物体状态和重复动作是否在被省略的帧中首次出现。</p>
<div id="timeline"></div><pre id="scores"></pre><script>
const data=__DATA__;const $=id=>document.getElementById(id);let current=0,timer;$('baseline').textContent=data.baseline;
data.clips.forEach((c,i)=>$('clip').add(new Option(c.id+' | '+c.filtered+'/'+c.frames.length+' filtered',i)));
function update(){const c=data.clips[+$('clip').value],i=+$('slider').value;current=i;let j=i;const field=$('naive').checked?'naive_keep':'keep';while(j>0&&!c.frames[j][field])j--;const a=c.frames[i],b=c.frames[j];$('query').textContent=c.query;$('original').src=a.image;$('selected').src=b.image;$('l').textContent='完整输入：'+a.source_time.toFixed(2)+' 秒';$('r').textContent='最近保留：'+b.source_time.toFixed(2)+' 秒';$('info').textContent=(a[field]?'KEEP':'FILTERED')+' | '+a.reason+' | '+(i+1)+'/'+c.frames.length;$('scores').textContent=JSON.stringify(a.scores,null,2);$('timeline').replaceChildren();c.frames.forEach((f,k)=>{const b=document.createElement('button');b.textContent=f.source_time.toFixed(0);b.className=f[field]?'keep':'drop';b.onclick=()=>{$('slider').value=k;update()};$('timeline').append(b)})}
function choose(){$('slider').max=data.clips[+$('clip').value].frames.length-1;$('slider').value=0;update()}
$('clip').onchange=choose;$('slider').oninput=update;$('naive').onchange=update;
$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{const max=+$('slider').max;$('slider').value=(current+1)%(max+1);update()},800)};
$('next').onclick=()=>{const c=data.clips[+$('clip').value],field=$('naive').checked?'naive_keep':'keep';for(let n=1;n<=c.frames.length;n++){let j=(current+n)%c.frames.length;if(!c.frames[j][field]){$('slider').value=j;update();break}}};
for(const id of ['original','selected'])$(id).onclick=()=>window.open($(id).src);choose();
</script></html>'''


def audit(manifest,destination,config,*,naive_threshold=.08):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path(manifest).read_text())
    write_json(destination/'selection.json',manifest)
    result={'config':asdict(config),'baseline':manifest.get('baseline','existing 1 FPS benchmark inputs'),
            'manual_review':'not yet reviewed','naive_threshold':naive_threshold,'clips':[]}
    result['source_sha256']={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                             for name in ('rgb_filter.py','rgb_audit.py')}
    began=time.monotonic()
    all_dropped=[];protected=[];nearest=[]
    with (destination/'decisions.jsonl').open('w') as log:
        for spec in manifest['clips']:
            if not re.fullmatch(r'[A-Za-z0-9_-]+',spec['id']):raise ValueError('Unsafe clip ID')
            selector=RGBFrameFilter(config)
            folder=destination/'frames'/spec['id'];folder.mkdir(parents=True)
            incoming=list(frames(spec));rows=[];naive_rgb=None;naive_time=None
            for i,(frame,source_time) in enumerate(incoming):
                force='first_frame' if i==0 else 'end_of_stream' if i==len(incoming)-1 else None
                decision=selector.decide(frame,force_reason=force)
                rgb,_=selector._rgb(frame)
                naive_distance=float(np.max(np.abs(rgb.astype(np.int16)-naive_rgb.astype(np.int16)),axis=2).mean()/255) if naive_rgb is not None and rgb.shape==naive_rgb.shape else 1.
                naive_reference=next((r for r in reversed(rows) if r['naive_keep']),None)
                naive_keep=bool(force or naive_time is None or frame.video_time-naive_time>=config.max_gap_seconds-1e-9 or naive_distance>=naive_threshold)
                if naive_keep:naive_rgb=rgb;naive_time=frame.video_time
                path=folder/f'{i:05d}.jpg'
                raw=base64.b64decode(frame.image.split(',',1)[1])
                if frame.image.startswith('data:image/jpeg;'):path.write_bytes(raw)
                else:Image.open(io.BytesIO(raw)).convert('RGB').save(path,quality=95)
                row={**decision,'source_time':source_time,'image':str(path.relative_to(destination)),
                     'naive_keep':naive_keep,'naive_distance':naive_distance,
                     'naive_reference_id':naive_reference['frame_id'] if naive_reference else None}
                rows.append(row);log.write(json.dumps({'clip':spec['id'],**row},ensure_ascii=False)+'\n')
            clip={**spec,**selector.summary(),'frames':rows,
                  'naive_filtered':sum(not r['naive_keep'] for r in rows)}
            result['clips'].append(clip)
            by_id={r['frame_id']:r for r in rows}
            for row in rows:
                reference=by_id.get(row['reference_id'])
                if reference:
                    item=(clip,row,reference)
                    if not row['keep']:all_dropped.append(item)
                    if row['keep'] and not row['naive_keep']:protected.append(item)
                    nearest.append(item)
            print(json.dumps({'clip':spec['id'],'frames':len(rows),'filtered':selector.filtered,
                              'naive_filtered':clip['naive_filtered']},ensure_ascii=False),flush=True)
    result.update(observed=sum(c['observed'] for c in result['clips']),
                  filtered=sum(c['filtered'] for c in result['clips']),
                  naive_filtered=sum(c['naive_filtered'] for c in result['clips']),
                  processing_seconds=sum(c['processing_seconds'] for c in result['clips']),
                  wall_seconds=time.monotonic()-began)
    write_json(destination/'report.json',result)
    (destination/'index.html').write_text(PAGE.replace('__DATA__',json.dumps(result,ensure_ascii=False).replace('</','<\\/')))
    sheets=destination/'sheets';sheets.mkdir()
    for prefix,items in [('filtered',all_dropped),('protected',protected),
                         ('nearest',sorted(nearest,key=lambda item:item[1]['scores'].get('reference',{}).get('global',1))[:24])]:
        for offset in range(0,len(items),4):
            pair_sheet(destination,items[offset:offset+4],sheets/f'{prefix}-{offset//4:03d}.jpg',
                       f'{prefix.upper()} - manual inspection pairs {offset+1}..{min(offset+4,len(items))}')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--config',help='Harness config containing runtime.rgb_filter_* options')
    args=parser.parse_args()
    from .agent_context import AgentConfig
    runtime=json.loads(Path(args.config).read_text()).get('runtime',{}) if args.config else {}
    runtime['rgb_filter_enabled']=True
    result=audit(args.manifest,args.output,RGBFilterConfig.from_runtime(AgentConfig(**runtime)))
    print(json.dumps({k:result[k] for k in ('observed','filtered','naive_filtered','processing_seconds','wall_seconds')}))


if __name__=='__main__':main()

"""Inspect the selected MP4 streams and display one frame from each."""

import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps


OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'hubego-100k'
LABELS = {
    43773: '晾衣服',
    58235: '熨布料',
    54762: '熨叠床单',
}


def main():
    plan = json.loads((OUT / 'sample-plan.json').read_text(encoding='utf-8'))
    canvas = Image.new('RGB', (1200, 267), '#182822')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    clips = []
    for slot, sample in enumerate(plan['samples']):
        number = sample['episode_index']
        video = OUT / f'episode-{number}.mp4'
        report = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-show_entries',
            'format=duration,size:format_tags=creation_time,date,com.apple.quicktime.creationdate:'
            'stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate:stream_tags=creation_time,date',
            '-of', 'json', str(video),
        ]))
        at = sample['duration_s'] / 2
        frame = OUT / f'episode-{number}-frame.png'
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                        '-ss', f'{at:.3f}', '-i', str(video), '-frames:v', '1', str(frame)], check=True)
        with Image.open(frame) as original:
            view = ImageOps.contain(original, (392, 220))
        left = slot * 400 + 4
        canvas.paste(view, (left + (392 - view.width) // 2, 6 + (220 - view.height) // 2))
        name = LABELS.get(number, sample['description'])
        draw.text((left + 8, 236), f"{sample['date'][5:]}   {name}   |   #{number}", font=font, fill='#f3f4ec')
        clips.append({'episode_index': number, 'frame_seconds': round(at, 3), **report})
    canvas.save(OUT / 'hubego-three-day-preview.jpg', quality=92, optimize=True)
    print(json.dumps(clips, ensure_ascii=False))


if __name__ == '__main__':
    main()

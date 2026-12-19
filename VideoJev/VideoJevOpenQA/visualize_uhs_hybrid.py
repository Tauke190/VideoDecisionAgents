"""Video walk-through of where UHS's hybrid answering takes its 32 frames from, one MP4 per question.

For each question of a UHS --ground-only run, the video steps through the tree level by level:
  level d   VideoJev's probability per cell over the level's region (grey bars), the window it keeps
            (red, the smallest run holding --mass of the probability, which becomes level d+1's region),
            and, at every level above the last, the 8 highest-scoring cells OUTSIDE that window
            (and outside the final interval): one global-context frame at each cell's centre
            (level 0 orange, level 1 blue).
  final     the final interval (answer_windows, the last window widened to >= 30 s) with the 16 local
            frames spread evenly over it (purple).
The bottom shows the actual frames, in time order within each group, with their time and a green bar when
the frame lies inside LVBench's ground-truth clue span (green shading on every axis).
The frame times come from answer_from_windows.hybrid_times (the --window hybrid default), so they are exactly
the frames Qwen saw in the hybrid run. The last step is also saved as a PNG next to the MP4.

Usage: python VideoJevOpenQA/visualize_uhs_hybrid.py \
         --predictions VideoJevOpenQA/runs/UHS_vs_DenseVideoJev/uhs256/ground/predictions.jsonl \
         --answers VideoJevOpenQA/runs/UHS_vs_DenseVideoJev/uhs256/hybrid/predictions.jsonl \
         --ids lvbench/503,lvbench/2909 --out VideoJevOpenQA/figures/uhs_hybrid_viz
"""
import argparse
import json
from pathlib import Path
import sys
import textwrap

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_from_windows import hybrid_times  # noqa: E402
from hierarchical_videosiah import mmss, read_frames  # noqa: E402

W, H = 1920, 1080
AX0, AX1 = 300, 1880  # timeline x range
BG, INK, GRID, BAR = (255, 255, 255), (30, 30, 30), (200, 200, 200), (170, 175, 182)
CLUE, WINDOW, LOCAL = (205, 238, 205), (214, 39, 40), (142, 68, 173)
LEVEL = [(232, 134, 42), (46, 125, 215), (60, 160, 120), (120, 120, 120)]  # global-context colour per level
ON_CLUE = (44, 160, 44)


def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype(f'/usr/share/fonts/truetype/dejavu/{name}', size)
    except OSError:
        return ImageFont.load_default()


F = dict(title=font(26, True), text=font(20), small=font(16), tiny=font(13), label=font(19, True))


def context_cells(record, n=32, per_level=8, local='answer'):
    """Per level above the last: indices of the cells hybrid_times picks (same rule, kept per level)."""
    lo, hi = (record['answer_windows'] if local == 'answer' else [record['levels'][-1]['window']])[0]
    levels, picked, total = record['levels'], [], 0
    for level in (levels[:-1] if len(levels) > 1 else levels):
        start, cell, probs = level['span'][0], level['cell'], level['probabilities']
        wlo, whi = level['window']
        outside = [i for i in range(len(probs))
                   if (start + (i + 1) * cell <= wlo or start + i * cell >= whi)
                   and (start + (i + 1) * cell <= lo or start + i * cell >= hi)]
        best = sorted(outside, key=lambda i: -probs[i])[:max(0, min(per_level, n - 1 - total))]
        picked.append(best)
        total += len(best)
    return picked


def on_clue(t, spans):
    return any(a <= t <= b for a, b in spans)


class Axis:
    def __init__(self, y, height, lo, hi):
        self.y, self.h, self.lo, self.hi = y, height, lo, hi

    def x(self, t):
        return AX0 + (t - self.lo) / max(1e-9, self.hi - self.lo) * (AX1 - AX0)

    def clip(self, a, b):
        return max(a, self.lo), min(b, self.hi)

    def base(self):
        return self.y + self.h


def draw_axis(d, ax, label, sub, spans):
    d.text((30, ax.y + 4), label, font=F['label'], fill=INK)
    d.multiline_text((30, ax.y + 30), sub, font=F['small'], fill=(90, 90, 90), spacing=3)
    for a, b in spans:  # ground-truth clue
        a, b = ax.clip(a, b)
        if a < b:
            d.rectangle([ax.x(a), ax.y, max(ax.x(b), ax.x(a) + 2), ax.base()], fill=CLUE)
    d.line([AX0, ax.base(), AX1, ax.base()], fill=INK, width=2)
    for k in range(6):
        t = ax.lo + k * (ax.hi - ax.lo) / 5
        x = ax.x(t)
        d.line([x, ax.base(), x, ax.base() + 5], fill=INK)
        s = mmss(t) if ax.hi - ax.lo > 120 else f'{t:.1f}s'
        w = d.textlength(s, font=F['tiny'])
        d.text((min(max(x - w / 2, AX0), AX1 - w), ax.base() + 7), s, font=F['tiny'], fill=(90, 90, 90))


def draw_bars(d, ax, level, highlight=(), colour=None):
    start, cell, probs = level['span'][0], level['cell'], level['probabilities']
    top = max(probs) or 1.
    for i, p in enumerate(probs):
        x0, x1 = ax.x(start + i * cell), ax.x(start + (i + 1) * cell)
        h = max(1, p / top * (ax.h - 8))
        fill = colour if i in highlight else BAR
        d.rectangle([x0 + (0.5 if x1 - x0 > 3 else 0), ax.base() - h, max(x0 + 1, x1 - 0.5), ax.base()], fill=fill)


def draw_window(d, ax, a, b, colour=WINDOW, width=3, tag=None):
    x0, x1 = ax.x(a), max(ax.x(b), ax.x(a) + 3)
    d.rectangle([x0, ax.y - 2, x1, ax.base()], outline=colour, width=width)
    if tag:
        w = d.textlength(tag, font=F['tiny'])
        d.text((min(max(x0, AX0), AX1 - w), ax.y - 18), tag, font=F['tiny'], fill=colour)


def draw_ticks(d, ax, times, colour):
    for t in times:
        x = ax.x(t)
        d.line([x, ax.y + 2, x, ax.base()], fill=colour, width=2)
        d.ellipse([x - 4, ax.y - 2, x + 4, ax.y + 6], fill=colour)


def zoom(d, upper, lower, a, b):
    """Grey lines from the kept window on the upper axis to the full lower axis."""
    for t, x in ((a, AX0), (b, AX1)):
        d.line([upper.x(t), upper.base() + 22, x, lower.y - 4], fill=GRID, width=2)


def thumb_row(img, d, y, label, items, spans, size):
    """items: (time, frame array, colour). One row of up to 16 thumbnails."""
    tw, th = size
    d.text((30, y - 27), label[0], font=F['label'], fill=INK)
    d.text((40 + d.textlength(label[0], font=F['label']), y - 25), label[1], font=F['small'], fill=(90, 90, 90))
    x = 30
    for t, frame, colour in items:
        im = Image.fromarray(frame).resize((tw, th))
        d.rectangle([x - 3, y - 3, x + tw + 2, y + th + 2], fill=colour)
        img.paste(im, (x, y))
        s = mmss(t) if t >= 60 else f'{t:.1f}s'
        w = d.textlength(s, font=F['tiny'])
        d.text((x + (tw - w) / 2, y + th + 6), s, font=F['tiny'], fill=INK)
        if on_clue(t, spans):
            d.rectangle([x, y + th + 24, x + tw - 1, y + th + 29], fill=ON_CLUE)
        x += tw + 10


def render(record, answer, frames_by_time, step, n_steps, captions):
    levels, spans = record['levels'], record['spans']
    picked = context_cells(record)
    lo, hi = record['answer_windows'][0]
    duration = record['duration']
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)

    # header
    q = f'{record["id"]}  ({mmss(duration)} video)   Q: {record["question"]}'
    d.text((30, 14), textwrap.shorten(q, 150), font=F['title'], fill=INK)
    opts = '   '.join(f'{"ABCDEFGH"[i]}. {c}' for i, c in enumerate(record['choices']))
    d.text((30, 50), textwrap.shorten(opts, 170), font=F['text'], fill=(60, 60, 60))
    d.text((30, 82), captions[step], font=F['text'], fill=(0, 90, 160))
    d.text((AX1 - 170, 82), f'step {step + 1}/{n_steps}', font=F['small'], fill=(120, 120, 120))

    # rows: one per level + the final interval
    rows = len(levels) + 1
    top, gap = 150, 22
    row_h = (735 - top - gap * (rows - 1)) // rows
    axes = []
    for k in range(rows):
        y = top + 20 + k * (row_h + gap)
        span = levels[k]['span'] if k < len(levels) else [lo, hi]
        axes.append(Axis(y, row_h - 38, span[0], span[1]))

    for k, level in enumerate(levels):
        ax = axes[k]
        first = 2 * k  # step at which this level's bars appear (levels 0, 1, 2 -> steps 0, 2, 4)
        if step < first:
            continue
        a, b = level['span']
        last = k == len(levels) - 1
        sub = f'{level["frames"]} frames, {len(level["probabilities"])} cells\n{mmss(a)}-{mmss(b)} ({b - a:.0f} s)'
        draw_axis(d, ax, f'Level {k}' + (' (whole video)' if k == 0 else ''), sub, spans)
        show_ctx = not last and step >= first + 1 and k < len(picked)
        draw_bars(d, ax, level, highlight=set(picked[k]) if show_ctx else (), colour=LEVEL[k])
        if step >= first + 1 or last and step >= first:
            wa, wb = level['window']
            draw_window(d, ax, wa, wb, tag=f'kept window {wb - wa:.0f} s' if wb - wa >= 1 else
                        f'kept window {wb - wa:.1f} s')
            if k + 1 < len(levels) and step >= first + 2:
                zoom(d, ax, axes[k + 1], wa, wb)
        if show_ctx:
            start, cell = level['span'][0], level['cell']
            draw_ticks(d, ax, [start + (i + 0.5) * cell for i in picked[k]], LEVEL[k])
        if step == n_steps - 1 and k == 0:  # final: every frame Qwen sees, on the whole video
            ctx = [(level_k, levels[level_k]['span'][0] + (i + 0.5) * levels[level_k]['cell'])
                   for level_k, cells in enumerate(picked) for i in cells]
            for level_k, t in ctx:
                x = ax.x(t)
                d.polygon([(x, ax.base() + 2), (x - 5, ax.base() + 12), (x + 5, ax.base() + 12)], fill=LEVEL[level_k])
            d.rectangle([ax.x(lo), ax.base() + 2, max(ax.x(hi), ax.x(lo) + 3), ax.base() + 12], fill=LOCAL)
    local_step = 2 * len(levels) - 1
    if step >= local_step:
        ax = axes[-1]
        _, local = hybrid_times(record)
        draw_axis(d, ax, 'Final interval', f'last window widened to >= 30 s\n{mmss(lo)}-{mmss(hi)} '
                  f'({hi - lo:.0f} s)', spans)
        wa, wb = levels[-1]['window']
        draw_window(d, ax, wa, wb, tag='level-2 window' if len(levels) == 3 else 'last window')
        draw_ticks(d, ax, local, LOCAL)

    # thumbnails: global context (by level), then local
    size = (98, 55)
    ctx_items = []
    for k, cells in enumerate(picked):
        if step >= 2 * k + 1:
            lvl = levels[k]
            ctx_items += [(lvl['span'][0] + (i + 0.5) * lvl['cell'], LEVEL[k]) for i in cells]
    ctx_items.sort()
    thumb_row(img, d, 790, ('Global context', f'{len(ctx_items)} frames from levels '
                            f'0-{len(picked) - 1}'), [(t, frames_by_time(t), c) for t, c in ctx_items], spans, size)
    if step >= local_step:
        _, local = hybrid_times(record)
        thumb_row(img, d, 910, ('Local frames', f'{len(local)} over the final interval'),
                  [(t, frames_by_time(t), LOCAL) for t in local], spans, size)

    # legend
    y = 1030
    items = [(LEVEL[k], f'level-{k} context frame') for k in range(len(picked))] + [
        (LOCAL, 'local frame'), (WINDOW, 'kept window'), (CLUE, 'ground-truth clue'), (ON_CLUE, 'frame on clue')]
    x = 30
    for colour, text in items:
        d.rectangle([x, y + 3, x + 18, y + 17], fill=colour if colour != WINDOW else None,
                    outline=colour if colour == WINDOW else None, width=3)
        d.text((x + 24, y), text, font=F['small'], fill=INK)
        x += 50 + d.textlength(text, font=F['small'])
    if answer is not None and step == n_steps - 1:
        ok = answer.get('correct')
        s = f'Qwen3-VL-8B (hybrid, 32 frames): {answer.get("pred_letter")}   correct: {record["right_answer"]}'
        d.text((AX1 - d.textlength(s, font=F['label']), y - 2), s, font=F['label'],
               fill=ON_CLUE if ok else WINDOW)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', required=True, help='predictions.jsonl of a UHS --ground-only run')
    parser.add_argument('--answers', help='predictions.jsonl of its --window hybrid answering run (for the verdict)')
    parser.add_argument('--ids', required=True, help='Comma-separated question ids')
    parser.add_argument('--out', default='VideoJevOpenQA/figures/uhs_hybrid_viz')
    parser.add_argument('--video-root', default='data/benchmarks/lvbench/videos',
                        help='Looked up by file name when the stored video_path does not exist here')
    parser.add_argument('--seconds', type=float, default=3.5, help='Seconds per step')
    parser.add_argument('--fps', type=int, default=10)
    args = parser.parse_args()

    wanted = args.ids.split(',')
    records = {r['id']: r for r in map(json.loads, open(args.predictions)) if r['id'] in wanted}
    answers = {r['id']: r for r in map(json.loads, open(args.answers)) if r['id'] in wanted} if args.answers else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for qid in wanted:
        if qid not in records:
            print(f'{qid}: not in {args.predictions}, skipped')
            continue
        record = records[qid]
        path = Path(record['video_path'])
        if not path.exists():
            path = Path(args.video_root) / path.name
        ctx, local = hybrid_times(record)
        times = sorted(set(ctx + local))
        frames, _ = read_frames(str(path), times, 320)
        lookup = dict(zip(times, frames))

        levels = record['levels']
        captions = []
        for k, level in enumerate(levels):
            n_cells = len(level['probabilities'])
            if k == 0:
                captions.append(f'Level 0: VideoJev scores {n_cells} cells ({level["frames"]} frames) over the whole video')
            else:
                captions.append(f'Level {k}: zoom into the kept window, VideoJev scores {n_cells} cells '
                                f'({level["frames"]} frames) there')
            if k < len(levels) - 1:
                captions.append(f'Level {k}: keep the smallest window holding 80% of the probability; its 8 best '
                                f'cells OUTSIDE that window -> 8 global-context frames')
        captions.append('Final interval: the last window widened to >= 30 s -> 16 local frames spread evenly over it')
        captions.append('Qwen sees all 32 frames in time order: global context from the upper levels + local detail')
        n_steps = len(captions)

        mp4 = out / f'{qid.replace("/", "_")}.mp4'
        with av.open(str(mp4), 'w') as container:
            stream = container.add_stream('libx264', rate=args.fps)
            stream.width, stream.height, stream.pix_fmt = W, H, 'yuv420p'
            stream.options = {'crf': '20'}
            for step in range(n_steps):
                img = render(record, answers.get(qid), lambda t: lookup[t], step, n_steps, captions)
                hold = args.seconds * (2 if step == n_steps - 1 else 1)
                frame = av.VideoFrame.from_ndarray(np.asarray(img), format='rgb24')
                for _ in range(int(hold * args.fps)):
                    for packet in stream.encode(frame):
                        container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        img.save(mp4.with_suffix('.png'))
        on = lambda ts: sum(on_clue(t, record['spans']) for t in ts)
        print(f'{qid}: {mp4}  (context frames on clue {on(ctx)}/{len(ctx)}, local {on(local)}/{len(local)})')


if __name__ == '__main__':
    main()

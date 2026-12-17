"""System 2 only: answer multiple-choice questions with another video LLM from a UHS run's saved windows.

Reads predictions.jsonl of a hierarchical_videosiah.py run (no VideoJev is loaded) and, per question, shows the
chosen model frames picked from UHS's tree (--window, default hybrid; see below). With --window answer:
  default             the exact frames Qwen saw there (system2.times, re-read from the video)
  --answer-frames N   N frames spread evenly over answer_windows instead, t_i = a + (i + 0.5)(b - a) / N
                      (the same rule hierarchical_videosiah.py uses, so N = 32 reproduces the saved frames)
  --window final      UHS's own last window (levels[-1].window), without the --min-answer-window widening;
                      frames spread evenly over it by the same rule (--answer-frames, default 32)
  --window hybrid     (default) one frame budget (--answer-frames, default 32) spread over the UHS tree: at every
                      level above the last, --level-frames F (8) frames from that level's F highest-scoring cells
                      outside the window it chose (one frame at each cell's centre), and the rest over the final
                      interval (--local-window answer: answer_windows, final: levels[-1].window). With UHS's 3 levels:
                      8 from depth 0 + 8 from depth 1 + 16 in the final interval. Cells overlapping the final
                      interval are never used; if a level has too few cells left, the final interval gets the rest.
                      A one-level record (a flat Dense VideoJev scan) has no level above it, so its only level is
                      the context level: pass --level-frames 16 for the matched Dense + context baseline
                      (16 top cells outside its window + 16 in the window, the same 16/16 split as UHS).
                      Frames are shown in time order, each with its real time.

Same multiple-choice prompt, option format and greedy decoding as hierarchical_videosiah.py; the reply's first
option letter is the prediction. Timestamps: Qwen3-VL gets every frame's real time in the video natively (as in
the UHS run), Qwen2.5-VL gets the clip's frame rate (its temporal position ids), the other models get frame order
only. --timestamps text also lists the real times in the prompt, for every model.

--input images (Qwen families only) gives the frames as separate images instead of one video, so no two frames
are merged into one temporal patch: every frame gets its own visual tokens (about twice the tokens of the video
input). Qwen3-VL then gets each frame's real time as text right before it ('<12.5 seconds>', the label its video
input uses); the other Qwen models get frame order only, unless --timestamps text.
--frame-long-edge N (with --input images) gives every frame the same size, longer side exactly N px with the aspect
ratio kept (smaller videos are upscaled), and leaves it to the processor only to round to its patch grid
(--answer-max-pixels is not applied). N = 640 is the paper's setting: 1280x720 -> 640x360 (-> 640x352 on Qwen3-VL).

Models (--model): qwen3vl-8b, qwen25vl-7b, qwen2vl-7b, llava-ov-7b, internvl3-8b, or any Hugging Face id together
with --family {qwen3vl, qwen25vl, qwen2vl, llava-ov, internvl}.

Outputs in --out: predictions.jsonl (UHS record fields + this model's prediction, frame times, token count) and
summary.json (accuracy overall and per category). Resumes by id; torchrun shards questions over GPUs.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hierarchical_videosiah import LETTERS, PROMPT, mmss, parse_letter, read_frames  # noqa: E402

MODELS = {
    'qwen3vl-8b': ('Qwen/Qwen3-VL-8B-Instruct', 'qwen3vl'),
    'qwen25vl-7b': ('Qwen/Qwen2.5-VL-7B-Instruct', 'qwen25vl'),
    'qwen2vl-7b': ('Qwen/Qwen2-VL-7B-Instruct', 'qwen2vl'),
    'llava-ov-7b': ('llava-hf/llava-onevision-qwen2-7b-ov-hf', 'llava-ov'),
    'internvl3-8b': ('OpenGVLab/InternVL3-8B-hf', 'internvl'),
}
KEEP = ['id', 'video_path', 'question', 'answer', 'choices', 'right_answer', 'spans', 'sub_category', 'duration',
        'answer_windows']


def windows_of(record, which):
    """The answer windows of the UHS run, or UHS's last (unwidened) window."""
    return [list(record['levels'][-1]['window'])] if which == 'final' else record['answer_windows']


def hybrid_times(record, n=32, per_level=8, local='answer'):
    """(context, local) frame times. context: per level above the last, the per_level highest-scoring cells outside
    that level's chosen window (and outside the final interval), one frame at each cell's centre; local: the rest
    of the n frames spread evenly over the final interval."""
    lo, hi = windows_of(record, local)[0]
    context = []
    levels = record['levels']
    for level in (levels[:-1] if len(levels) > 1 else levels):
        start, cell, probs = level['span'][0], level['cell'], level['probabilities']
        wlo, whi = level['window']
        outside = [i for i in range(len(probs))
                   if (start + (i + 1) * cell <= wlo or start + i * cell >= whi)
                   and (start + (i + 1) * cell <= lo or start + i * cell >= hi)]
        best = sorted(outside, key=lambda i: -probs[i])[:max(0, min(per_level, n - 1 - len(context)))]
        context += [start + (i + 0.5) * cell for i in best]
    per = n - len(context)
    local_times = [lo + (i + 0.5) * (hi - lo) / per for i in range(per)]
    return sorted(context), local_times


def frame_times(record, n, which='answer', per_level=8, local='answer'):
    """Saved frame times (n None, answer windows) or n frames spread evenly over each window (or hybrid)."""
    if which == 'hybrid':
        return sorted(sum(hybrid_times(record, n or 32, per_level, local), []))
    if which == 'final':
        n = n or 32
    if not n:
        return record['system2']['times']
    windows = windows_of(record, which)
    per = max(1, n // len(windows))
    return [a + (i + 0.5) * (b - a) / per for a, b in sorted(windows) for i in range(per)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', required=True, help='predictions.jsonl of a hierarchical_videosiah.py run')
    parser.add_argument('--model', required=True, help=f'{", ".join(MODELS)} or a Hugging Face id (+ --family)')
    parser.add_argument('--family', choices=['qwen3vl', 'qwen25vl', 'qwen2vl', 'llava-ov', 'internvl'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--answer-frames', type=int, help='Resample N frames over the window (default: saved frames)')
    parser.add_argument('--window', choices=['hybrid', 'answer', 'final'], default='hybrid',
                        help='hybrid (default): context frames from every UHS level + the final interval (see above); '
                             'answer: the run\'s answer_windows; final: UHS\'s last window, not widened')
    parser.add_argument('--level-frames', type=int, default=8,
                        help='--window hybrid: frames from each level above the last (outside its chosen window); '
                             'a one-level (Dense) record takes them from its only level')
    parser.add_argument('--local-window', choices=['answer', 'final'], default='answer',
                        help='--window hybrid: the window the local frames are spread over')
    parser.add_argument('--answer-max-pixels', type=int, default=640 * 640,
                        help='Per-frame pixel cap for the Qwen models (LLaVA-OV / InternVL resize to fixed tiles)')
    parser.add_argument('--decode-max-edge', type=int, default=1280)
    parser.add_argument('--timestamps', choices=['native', 'text'], default='native')
    parser.add_argument('--input', choices=['video', 'images'], default='video',
                        help='Frames as one video, or as separate images (Qwen families only)')
    parser.add_argument('--frame-long-edge', type=int,
                        help='With --input images: resize every frame to this longer side (640 = paper), no pixel cap')
    parser.add_argument('--video-root', action='append', default=[],
                        help='Folder to look in (by file name) when a saved video_path does not exist here, e.g. '
                             'a run made on another machine; repeatable')
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    checkpoint, family = MODELS.get(args.model, (args.model, args.family))
    if family is None:
        parser.error('--family is required for a model outside the built-in list')
    if args.input == 'images' and family not in ('qwen3vl', 'qwen25vl', 'qwen2vl'):
        parser.error('--input images is only implemented for the Qwen families (LLaVA-OV / InternVL tile each image)')
    if args.frame_long_edge and args.input != 'images':
        parser.error('--frame-long-edge needs --input images')

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from tqdm import tqdm
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.video_utils import VideoMetadata

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(hours=12))

    rows = [json.loads(l) for l in Path(args.predictions).read_text().splitlines() if l.strip()]
    for r in rows:  # saved paths may come from another machine: find the same file name under --video-root
        if not os.path.exists(r['video_path']):
            for root in args.video_root:
                local_path = Path(root) / Path(r['video_path']).name
                if local_path.exists():
                    r['video_path'] = str(local_path)
                    break
    missing = sorted({r['video_path'] for r in rows if not os.path.exists(r['video_path'])})
    if missing:
        sys.exit(f'{len(missing)} videos not found (pass --video-root), e.g. {missing[0]}')
    rows = [r for r in rows if (r.get('levels') if args.window != 'answer' else r.get('answer_windows'))]
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shard = out / f'predictions_rank{rank}.jsonl'
    done = {json.loads(l)['id'] for l in shard.read_text().splitlines()} if shard.exists() else set()
    todo = [r for r in rows[rank::world] if r['id'] not in done]

    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map={'': local},
                                                        attn_implementation='flash_attention_2').eval()

    def cap_pixels(frames):
        """Downscale (T, H, W, 3) uint8 frames so that H * W <= --answer-max-pixels."""
        _, h, w, _ = frames.shape
        scale = (args.answer_max_pixels / (h * w)) ** 0.5
        if scale >= 1:
            return frames
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(max(28, round(h * scale)), max(28, round(w * scale))), mode='bilinear',
                          antialias=True)
        return x.clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy()

    def to_long_edge(frames, edge):
        """Resize (T, H, W, 3) uint8 frames so that max(H, W) == edge, aspect ratio kept (up- or downscaling)."""
        _, h, w, _ = frames.shape
        size = (round(h * edge / max(h, w)), round(w * edge / max(h, w)))
        if size == (h, w):
            return frames
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=size, mode='bilinear', antialias=True)
        return x.clamp(0, 255).round().byte().permute(0, 2, 3, 1).numpy()

    def answer(row):
        times = frame_times(row, args.answer_frames, args.window, args.level_frames, args.local_window)
        clock = time.perf_counter()
        frames, actual = read_frames(row['video_path'], times, args.frame_long_edge or args.decode_max_edge)
        if args.frame_long_edge:
            frames = to_long_edge(frames, args.frame_long_edge)
        decode_s = time.perf_counter() - clock
        options = '\n'.join(f'{LETTERS[i]}:{c}' for i, c in enumerate(row['choices']))
        text = PROMPT.format(question=row['question'], options=options)
        if args.timestamps == 'text':
            text = ('The video frames were taken at these times in the video: '
                    + ', '.join(mmss(t) for t in actual) + '.\n' + text)
        if args.input == 'images':
            content = []
            for t in actual:
                if family == 'qwen3vl' and args.timestamps == 'native':  # == the time label of its video input
                    content.append({'type': 'text', 'text': f'<{t:.1f} seconds>'})
                content.append({'type': 'image'})
        else:
            content = [{'type': 'video'}]
        messages = [{'role': 'user', 'content': content + [{'type': 'text', 'text': text}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        clock = time.perf_counter()
        if args.input == 'images':  # one image per frame, each capped at --answer-max-pixels
            ip = processor.image_processor
            cap = {} if args.frame_long_edge else dict(  # fixed size: the processor only rounds to its grid
                size=dict(shortest_edge=ip.size['shortest_edge'], longest_edge=args.answer_max_pixels))
            inputs = processor(text=[prompt], images=list(frames), return_tensors='pt', **cap)
        elif family == 'qwen3vl':  # == hierarchical_videosiah.py: fps=1 + indices = seconds -> real times in prompt
            metadata = VideoMetadata(total_num_frames=len(actual), fps=1.0, duration=float(actual[-1]) + 1,
                                     frames_indices=[round(t, 2) for t in actual])
            vp = processor.video_processor
            inputs = processor(text=[prompt], videos=[frames], video_metadata=[metadata], do_sample_frames=False,
                               size=dict(shortest_edge=vp.size['shortest_edge'],
                                         longest_edge=len(actual) * args.answer_max_pixels), return_tensors='pt')
        elif family in ('qwen25vl', 'qwen2vl'):
            extra = {}
            if family == 'qwen25vl':  # temporal position ids follow the clip's real frame rate
                span = max(actual[-1] - actual[0], 1e-3)
                extra['fps'] = (len(actual) - 1) / span if len(actual) > 1 else 1.0
            inputs = processor(text=[prompt], videos=[cap_pixels(frames)], do_sample_frames=False,
                               return_tensors='pt', **extra)
        else:  # llava-ov, internvl: the processor resizes every frame to its fixed tile
            inputs = processor(text=[prompt], videos=[frames], do_sample_frames=False, return_tensors='pt')
        inputs = inputs.to(model.device, dtype=torch.bfloat16)
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        reply = processor.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        return reply, dict(times=[round(t, 2) for t in actual], input=args.input, frame_size=list(frames.shape[1:3]),
                           image_grid=inputs['image_grid_thw'].tolist()[:1] if args.input == 'images' else None,
                           input_tokens=int(inputs['input_ids'].shape[1]),
                           decode_s=decode_s, answer_s=time.perf_counter() - clock)

    shards = [out / f'predictions_rank{r}.jsonl' for r in range(world)]
    mine = {r['id'] for r in rows}

    def finished():  # questions answered so far on all GPUs (each GPU appends to its own shard)
        ids = set()
        for f in shards:
            if f.exists():
                ids.update(json.loads(l)['id'] for l in f.read_text().splitlines() if l.strip())
        return len(ids & mine)

    bar = tqdm(total=len(rows), initial=finished(), desc=f'{args.model} ({world} GPU)', unit='q',
               dynamic_ncols=True, smoothing=0.05, disable=rank != 0)
    with shard.open('a') as stream, torch.inference_mode():
        for row in todo:
            reply, system2 = answer(row)
            letter = parse_letter(reply, len(row['choices']))
            record = {k: row[k] for k in KEEP if k in row}
            record.update(model=checkpoint, prediction=reply, pred_letter=letter,
                          correct=letter == row['right_answer'], uhs_correct=row.get('correct'),
                          answer_frames=len(system2['times']), system2=system2, settings=vars(args))
            record['window'] = args.window
            record['windows_used'] = windows_of(row, args.local_window if args.window == 'hybrid' else args.window)
            if args.window == 'hybrid':
                g, _ = hybrid_times(row, args.answer_frames or 32, args.level_frames, args.local_window)
                record['context_times'] = [round(t, 2) for t in g]
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            if rank == 0:
                bar.update(finished() - bar.n)
    if rank == 0:  # keep the bar moving while the other GPUs finish their shards
        while bar.n < len(rows):
            time.sleep(5)
            bar.update(finished() - bar.n)
            if world == 1:
                break
        bar.close()

    if world > 1:
        dist.barrier()
    if rank == 0:
        merged = {}
        for f in sorted(out.glob('predictions_rank*.jsonl')):
            for line in f.read_text().splitlines():
                merged[json.loads(line)['id']] = json.loads(line)
        records = [merged[r['id']] for r in rows if r['id'] in merged]
        (out / 'predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
        n = len(records) or 1
        categories = {}
        for r in records:
            for c in filter(None, (r.get('sub_category') or '').split(', ')):
                categories.setdefault(c, []).append(r['correct'])
        summary = dict(model=checkpoint, input=args.input, window=args.window, questions=len(records),
                       accuracy=round(sum(r['correct'] for r in records) / n, 4),
                       uhs_run_accuracy=round(sum(bool(r['uhs_correct']) for r in records) / n, 4),
                       unparsed=sum(r['pred_letter'] is None for r in records),
                       mean_frames=round(sum(r['answer_frames'] for r in records) / n, 1),
                       mean_input_tokens=round(sum(r['system2']['input_tokens'] for r in records) / n),
                       mean_seconds=dict(decode=round(sum(r['system2']['decode_s'] for r in records) / n, 2),
                                         answer=round(sum(r['system2']['answer_s'] for r in records) / n, 2)),
                       per_category={c: dict(n=len(v), accuracy=round(sum(v) / len(v), 4))
                                     for c, v in sorted(categories.items())},
                       predictions=str(out / 'predictions.jsonl'))
        (out / 'summary.json').write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != 'per_category'}))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

"""Uncertainty-aware hierarchical sampling (UHS) for multiple-choice long-video QA (CG-Bench).

System 1 -- VideoJev-4B grounding, a fixed-depth zoom chain (every question zooms --max-depth levels):
  level d: --frames / 2^d frames (128 -> 64 -> 32, <= --max-fps) uniformly over the current region, or the
           d-th entry of --level-frames for any other schedule (e.g. 256,64,32)
           -> one membership probability sigmoid(logit) per cell (1 cell = 2 frames).
  The next region = the smallest contiguous run of cells holding --mass of the probability: narrow when
  VideoJev is peaked, wide when it is spread out, so confidence only decides how far the region shrinks.
  Level 0 searches the whole video. --max-depth 1 = a flat scan (the Top-1 / Dense-N baselines).
  --grounding-tokens-per-frame 64,96,200 caps spatial detail before the ViT at each of three levels.
  Counts average over each two-frame cell. The native grid can round down below the cap.
System 2 -- Qwen3-VL-8B-Instruct (--answer-model) answers the multiple-choice question (greedy) from --answer-frames frames spread
  evenly over the last region, widened around its centre to >= --min-answer-window seconds, given as one
  video with real timestamps at up to --answer-max-pixels per frame.

--fixed-window skips System 1 (baselines): full = uniform over the whole video, clue = over the ground-truth
clue spans (oracle), blind = question and options only. --ground-only / --reuse split System 1 and 2 into
separate runs (large grounding contexts fit without Qwen on the GPU). --start-from takes the first levels of
another --ground-only run with the same System 1 settings (e.g. the Dense-N flat scan as level 0 of a UHS run
with --frames N) and grounds only the deeper levels, so both runs share the identical level 0.

Frames are read by seeking (only the needed frames are decoded, never the whole video).
Outputs in --out: predictions.jsonl (every level's probabilities and regions are stored), inspect.md
(per-question walk-through with a probability sparkline per level), summary.json. Resumes by id;
torchrun shards questions over GPUs.
"""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from videojev_runtime import videojev_modules  # noqa: E402

# CG-Bench multiple choice (option format as in VLMEvalKit)
PROMPT = 'Question: {question}\n{options}\nAnswer with the option\'s letter from the given choices directly.'
LETTERS = 'ABCDEFGH'
BARS = '▁▂▃▄▅▆▇█'


def parse_letter(text, n):
    """First standalone option letter in the reply, or None."""
    m = re.search(rf'\b([{LETTERS[:n]}])\b', text or '')
    return m.group(1) if m else None


def lvbench_spans(reference):
    """LVBench time_reference 'mm:ss-mm:ss' (minutes may exceed 99) -> [[a, b]] in seconds; [] if missing."""
    m = re.fullmatch(r'(\d+):(\d+)-(\d+):(\d+)', str(reference).strip())
    if not m:
        return []
    a, b = int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])
    return [[float(min(a, b)), float(max(a, b))]]


def mmss(seconds):
    seconds = int(round(seconds))
    return f'{seconds // 60:d}:{seconds % 60:02d}'


def video_duration(path):
    import av
    with av.open(path) as container:
        stream = container.streams.video[0]
        return float(stream.duration * stream.time_base) if stream.duration is not None else container.duration / 1e6


def read_frames(path, times, max_edge):
    """RGB frames nearest to each (increasing) time in seconds, by seeking; one fixed size per call."""
    import av
    import numpy as np
    frames, actual, size = [], [], None

    def rgb(frame):
        nonlocal size
        if size is None:
            scale = min(1., max_edge / max(frame.width, frame.height)) if max_edge else 1.
            size = (max(2, round(frame.width * scale / 2) * 2), max(2, round(frame.height * scale / 2) * 2))
        return frame.to_ndarray(format='rgb24', width=size[0], height=size[1])

    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'SLICE'  # 'AUTO' (frame threading) deadlocks on some HEVC zoom decodes
        base = float(stream.time_base)
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.
        decoder, previous, current = None, None, None
        for target in times:
            if decoder is None or current is None or target > current[1] + 2.0:
                container.seek(max(0, int((target + origin) / base)), stream=stream, backward=True, any_frame=False)
                decoder, previous, current = container.decode(stream), None, None
            while current is None or current[1] < target:
                try:
                    frame = next(decoder)
                except StopIteration:
                    break
                if frame.pts is None:
                    continue
                previous, current = current, (frame, float(frame.pts * frame.time_base) - origin)
            options = [x for x in (previous, current) if x is not None]
            if not options:
                raise ValueError(f'no frame decodable near {target:.2f}s in {path}')
            frame, stamp = min(options, key=lambda x: abs(x[1] - target))
            frames.append(rgb(frame))
            actual.append(stamp)
    return np.stack(frames), actual


def mass_interval(probs, mass):
    """Smallest contiguous run of cells [a, b] holding >= mass of the total probability (two pointers)."""
    target, best, j, acc = mass * sum(probs), (0, len(probs) - 1), 0, 0.
    for i in range(len(probs)):
        while j < len(probs) and acc < target:
            acc += probs[j]
            j += 1
        if acc >= target and (j - 1 - i) < (best[1] - best[0]):
            best = (i, j - 1)
        acc -= probs[i]
    return best


def grounding_caps(value, depth):
    """Normalize a single cap or a level schedule for storage and prefix reuse."""
    if value is None:
        return None
    caps = [int(item) for item in value.split(',')]
    if len(caps) not in (1, depth) or min(caps) < 1:
        raise ValueError('expected one positive integer or one per level')
    return caps * depth if len(caps) == 1 else caps


def grounding_pixel_cap(vp, n, height, width, max_pixels, token_budget):
    """Largest native resize cap fitting the clip's post-merge visual token budget."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    factor = vp.patch_size * vp.merge_size
    cells = math.ceil(n / vp.temporal_patch_size)

    def geometry(cap):
        h, w = smart_resize(n, height, width, temporal_factor=vp.temporal_patch_size,
                            factor=factor, min_pixels=vp.size['shortest_edge'], max_pixels=n * cap)
        return cells * (h // factor) * (w // factor)

    low, high = max(factor ** 2, math.ceil(vp.size['shortest_edge'] / n)), max_pixels
    if geometry(low) > token_budget:
        raise ValueError(f'clip cannot fit {token_budget} visual tokens at minimum resolution')
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if geometry(mid) <= token_budget else (low, mid - 1)
    return low


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--questions', default='data/benchmarks/cgbench/questions.jsonl',
                        help='jsonl with query/question, choices, right_answer, spans, video_path (relative to it)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--ids', help='Comma-separated question ids to run instead of the first --limit')
    parser.add_argument('--sample', type=int, help='Random sample of N questions (seeded) instead of the first --limit')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint', default='ZhuYuhan/VideoJev-4B')
    parser.add_argument('--answer-model', default='Qwen/Qwen3-VL-8B-Instruct')
    # System 1
    parser.add_argument('--frames', type=int, default=128, help='Frames at level 0 (even); halved at each deeper level')
    parser.add_argument('--max-depth', type=int, default=3, help='Grounding levels per question (level 0 included)')
    parser.add_argument('--level-frames',
                        help='Comma-separated frames per level, e.g. 256,64,32 (sets --frames to the first entry and '
                             '--max-depth to the count); default: --frames halved at each level')
    parser.add_argument('--mass', type=float, default=0.8, help='Probability share the next region must hold')
    parser.add_argument('--max-fps', type=float, default=4.0, help='Sampling-rate ceiling inside short regions')
    parser.add_argument('--grounding-max-pixels', type=int, default=640 * 640, help='Per-frame cap (official 640*640)')
    parser.add_argument('--grounding-tokens-per-frame',
                        help='Maximum visual tokens per decoded frame, averaged over a pair. Supply one cap '
                             'or a comma-separated cap per level, e.g. 64,96,200. Pixel and context limits still apply.')
    parser.add_argument('--context', type=int, default=32768)
    parser.add_argument('--decode-max-edge', type=int, default=1280)
    # System 2
    parser.add_argument('--answer-frames', type=int, default=32)
    parser.add_argument('--min-answer-window', type=float, default=30.,
                        help='Widen the last region around its centre to at least this many seconds')
    parser.add_argument('--answer-max-pixels', type=int, default=640 * 640)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    # modes
    parser.add_argument('--ground-only', action='store_true', help='Run System 1 only (no Qwen answer)')
    parser.add_argument('--reuse', help='predictions.jsonl of a --ground-only run: reuse its grounding, run System 2 only')
    parser.add_argument('--start-from',
                        help='predictions.jsonl of a --ground-only run with the same System 1 settings: take its '
                             'levels as the first levels and ground only the deeper ones')
    parser.add_argument('--fixed-window', choices=['full', 'clue', 'blind'],
                        help='Skip System 1: --answer-frames frames uniformly over the whole video (full), over the '
                             'ground-truth clue spans (clue, oracle), or no video at all (blind, the answer-prior floor)')
    args = parser.parse_args()
    if args.level_frames:
        try:
            schedule = [int(x) for x in args.level_frames.split(',')]
        except ValueError:
            parser.error('--level-frames must be comma-separated integers, e.g. 256,64,32')
        args.frames, args.max_depth = schedule[0], len(schedule)
    else:
        schedule = [args.frames // 2 ** d // 2 * 2 for d in range(args.max_depth)]
    if any(n % 2 or n < 4 for n in schedule):
        parser.error(f'frames per level must be even and >= 4, got {schedule}')
    args.level_frames = schedule
    try:
        args.grounding_tokens_per_frame = grounding_caps(args.grounding_tokens_per_frame, args.max_depth)
    except ValueError as exc:
        parser.error(f'--grounding-tokens-per-frame: {exc}')

    import numpy as np
    import torch
    import torch.distributed as dist
    from tqdm import tqdm
    from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
    from transformers.video_utils import VideoMetadata

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group('gloo', timeout=timedelta(hours=12))

    source = Path(args.questions)
    rows = [json.loads(l) for l in source.read_text().splitlines()]
    official = source.parent / 'official.jsonl'  # LVBench: clue spans live in the official metadata
    references = {str(a['uid']): a.get('time_reference') for l in official.read_text().splitlines()
                  for a in json.loads(l)['qa']} if official.exists() else {}
    for r in rows:
        r.setdefault('question', r.get('query'))
        if 'choices' not in r and 'options' in r:  # LVBench: options 'A. text' + answer_index
            r['choices'] = [re.sub(r'^\s*\(?[A-H][.):]\s*', '', o) for o in r['options']]
            r['right_answer'] = LETTERS[r['answer_index']]
            r['answer'] = r['choices'][r['answer_index']]
            r.setdefault('sub_category', ', '.join(r.get('question_type', [])))
            r.setdefault('spans', lvbench_spans(references.get(str(r.get('uid')))))
        r.setdefault('answer', '')
    if args.sample:
        import random
        rows = sorted(random.Random(args.seed).sample(rows, args.sample), key=lambda r: r['id'])
    if args.ids:
        wanted = args.ids.split(',')
        rows = [r for r in rows if r['id'] in wanted]
    elif args.limit:
        rows = rows[:args.limit]
    for row in rows:
        row['video_path'] = str((source.parent / row['video_path']).resolve())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shard = out / f'predictions_rank{rank}.jsonl'
    done = set()
    if shard.exists():
        for line in shard.read_text().splitlines():
            saved = json.loads(line)
            if saved['settings'].get('grounding_tokens_per_frame') != args.grounding_tokens_per_frame:
                sys.exit('Different --grounding-tokens-per-frame in existing predictions. Use a new --out.')
            done.add(saved['id'])
    todo = [r for r in rows[rank::world] if r['id'] not in done]

    reuse = {json.loads(l)['id']: json.loads(l) for l in open(args.reuse)} if args.reuse else None
    start_from = {}
    if args.start_from:
        start_from = {json.loads(l)['id']: json.loads(l) for l in open(args.start_from) if l.strip()}
        same = ['checkpoint', 'frames', 'context', 'mass', 'max_fps', 'grounding_max_pixels', 'decode_max_edge']
        theirs = next(iter(start_from.values()))['settings']
        differ = {k: (theirs.get(k), getattr(args, k)) for k in same if theirs.get(k) != getattr(args, k)}
        shared = min(theirs['max_depth'], args.max_depth)
        old_caps = (theirs.get('grounding_tokens_per_frame') or [])[:shared]
        new_caps = (args.grounding_tokens_per_frame or [])[:shared]
        if old_caps != new_caps:
            differ['grounding_tokens_per_frame'] = old_caps, new_caps
        if differ:
            sys.exit(f'--start-from was grounded with other System 1 settings (theirs, ours): {differ}')
        missing = [r['id'] for r in todo if r['id'] not in start_from]
        if missing:
            sys.exit(f'--start-from lacks {len(missing)} questions, e.g. {missing[0]}')
    if reuse:
        todo = [r for r in todo if r['id'] in reuse]
    elif not args.fixed_window:
        vj_processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
        vj = AutoModel.from_pretrained(args.checkpoint, trust_remote_code=True, dtype=torch.bfloat16,
                                       device_map={'': local}, attn_implementation='flash_attention_2')
        vj.prepare_for_inference()
        modules = videojev_modules(vj)
        processing, temporal = modules['processing_videojev'], modules['videojev_temporal']
    if not args.ground_only:
        qa_processor = AutoProcessor.from_pretrained(args.answer_model)
        qa = AutoModelForImageTextToText.from_pretrained(args.answer_model, dtype=torch.bfloat16,
                                                         attn_implementation='flash_attention_2',
                                                         device_map={'': local}).eval()

    def native_record(video, length, fps, depth):
        """== processing.prepare_video after read_video, for an arbitrary uniform clip of `length` s."""
        n, height, width, _ = video.shape
        vp = vj_processor.video_processor
        budget = args.context * 4 // 5

        if args.grounding_tokens_per_frame is not None:
            budget = min(budget, n * args.grounding_tokens_per_frame[depth])
        cap = grounding_pixel_cap(vp, n, height, width, args.grounding_max_pixels, budget)
        meta = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
        native = vp(videos=[video], video_metadata=[meta], do_sample_frames=False,
                    size=dict(shortest_edge=vp.size['shortest_edge'], longest_edge=n * cap), return_tensors='pt')
        grid = native['video_grid_thw'][0].tolist()
        tokens = math.prod(grid) // vp.merge_size ** 2
        if tokens > budget:
            raise ValueError(f'processor produced {tokens} visual tokens above the {budget} token budget')
        times, bounds = temporal.pair_timeline(np.arange(n, dtype=np.float64) / fps, length)
        return native['pixel_values_videos'], dict(
            frames=n, fps=fps, grid_thw=grid, tokens=tokens, score_times=times.tolist(),
            score_bounds=bounds.tolist(), sampled_duration=length)

    def ground(path, start, end, query, depth):
        """One level: score the region [start, end] and return the next region (--mass of the probability)."""
        length = end - start
        budget = args.level_frames[depth]  # fewer frames per level: the region is much shorter
        n = max(4, min(budget, int(length * args.max_fps) // 2 * 2))
        fps = n / length
        clock = time.perf_counter()
        video, _ = read_frames(path, start + np.arange(n) / fps, args.decode_max_edge)
        decode_s = time.perf_counter() - clock
        clock = time.perf_counter()
        pixels, record = native_record(video, length, fps, depth)
        torch.cuda.synchronize()  # GPU-only timers: vision encode and LM forward, without CPU preprocessing
        gpu = time.perf_counter()
        features = vj.encode_video(pixels, torch.tensor([record['grid_thw']]))
        torch.cuda.synchronize()
        encode_s = time.perf_counter() - gpu
        (batch, _), = list(processing.prepare_query_groups(
            vj_processor, record, [dict(id='q', task='grounding', query=query)], args.context))
        torch.cuda.synchronize()
        gpu = time.perf_counter()
        output = vj(**batch, visual_features=features)
        logits = output.logits[0, :int(output.score_mask[0].sum())].float().cpu().numpy()
        torch.cuda.synchronize()
        forward_s = time.perf_counter() - gpu
        ground_s = time.perf_counter() - clock
        bounds = np.asarray(record['score_bounds'])
        probs = 1 / (1 + np.exp(-logits.astype(np.float64)))
        a, b = mass_interval(probs.tolist(), args.mass)
        return dict(depth=depth, span=[start, end], frames=n, fps=fps, cell=2 / fps, grid=record['grid_thw'],
                    window=[start + bounds[a, 0], start + bounds[b, 1]], window_cells=[int(a), int(b)],
                    confidence=float(probs[a:b + 1].sum() / probs.sum()), peak=float(probs[a:b + 1].max()),
                    probabilities=[round(float(p), 5) for p in probs], decode_s=decode_s, ground_s=ground_s,
                    tokens=record['tokens'], encode_s=encode_s, forward_s=forward_s)

    def answer(path, windows, question, choices, per_window):
        """Qwen's letter from per_window frames spread evenly over each window (no windows = blind)."""
        options = '\n'.join(f'{LETTERS[i]}:{c}' for i, c in enumerate(choices))
        text = PROMPT.format(question=question, options=options)
        windows = sorted(windows)
        decode_s, actual, videos, metas, content = 0., [], None, None, []
        if windows:
            times = np.concatenate([a + (np.arange(per_window) + 0.5) * (b - a) / per_window for a, b in windows])
            clock = time.perf_counter()
            frames, actual = read_frames(path, times, args.decode_max_edge)
            decode_s = time.perf_counter() - clock
            # fps=1 with frame "indices" = seconds makes the processor print each frame group's real time.
            videos = [frames]
            metas = [VideoMetadata(total_num_frames=len(actual), fps=1.0,
                                   frames_indices=[round(t, 2) for t in actual], duration=float(actual[-1]) + 1)]
            content = [{'type': 'video'}]
        clock = time.perf_counter()
        content.append({'type': 'text', 'text': text})
        prompt = qa_processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        if videos:
            vp = qa_processor.video_processor
            inputs = qa_processor(text=[prompt], videos=videos, video_metadata=metas, do_sample_frames=False,
                                  size=dict(shortest_edge=vp.size['shortest_edge'],
                                            longest_edge=len(actual) * args.answer_max_pixels),
                                  return_tensors='pt').to(qa.device)
        else:
            inputs = qa_processor(text=[prompt], return_tensors='pt').to(qa.device)
        torch.cuda.synchronize()  # GPU-only timer: Qwen generate (vision encode + prefill + decode)
        gpu = time.perf_counter()
        generated = qa.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        generate_s = time.perf_counter() - gpu
        reply = qa_processor.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        return reply, dict(times=[round(t, 2) for t in actual],
                           grid=inputs['video_grid_thw'].tolist() if videos else [],
                           input_tokens=int(inputs['input_ids'].shape[1]), decode_s=decode_s, generate_s=generate_s,
                           new_tokens=int(generated.shape[1] - inputs['input_ids'].shape[1]),
                           answer_s=time.perf_counter() - clock)

    with shard.open('a') as stream, torch.inference_mode():
        for row in tqdm(todo, desc=f'GPU {rank}', unit='q', position=rank, dynamic_ncols=True):
            path = row['video_path']
            seed = start_from.get(row['id'])
            duration = (reuse or start_from)[row['id']]['duration'] if (reuse or seed) else video_duration(path)
            levels = []
            if args.fixed_window == 'blind':
                windows, per_window = [], 0
            elif args.fixed_window == 'full':
                windows, per_window = [[0.0, duration]], args.answer_frames
            elif args.fixed_window == 'clue':  # merged clue spans; the frame budget is split evenly over them
                windows = []
                for a, b in sorted(row['spans']):
                    if windows and a <= windows[-1][1]:
                        windows[-1][1] = max(windows[-1][1], b)
                    else:
                        windows.append([a, b])
                windows = [[a - 1, b + 1] if b - a < 1 else [a, b] for a, b in windows]  # point clues: +-1 s
                windows = [[max(0.0, a), min(duration, b)] for a, b in windows]
                if not windows:  # no clue annotation (2 LVBench questions): fall back to the whole video
                    windows = [[0.0, duration]]
                per_window = max(2, args.answer_frames // len(windows))
            else:
                if reuse:
                    levels = reuse[row['id']]['levels']
                else:
                    if seed:  # shared first levels (their timings are kept: they were really spent)
                        levels = [dict(l, reused_from=args.start_from) for l in seed['levels'][:args.max_depth]]
                    span = tuple(levels[-1]['window']) if levels else (0.0, duration)
                    for depth in range(len(levels), args.max_depth):
                        levels.append(ground(path, *span, row['question'], depth))
                        span = tuple(levels[-1]['window'])
                # the last region, widened around its centre and shifted back inside the video if it spills over
                lo, hi = levels[-1]['window']
                width = min(duration, max(hi - lo, args.min_answer_window))
                lo = min(max(0.0, (lo + hi - width) / 2), duration - width)
                windows, per_window = [[lo, lo + width]], args.answer_frames
            if args.ground_only:
                prediction, system2, mcq = None, dict(decode_s=0.0, answer_s=0.0), {}
            else:
                prediction, system2 = answer(path, windows, row['question'], row['choices'], per_window)
                letter = parse_letter(prediction, len(row['choices']))
                mcq = dict(pred_letter=letter, correct=letter == row['right_answer'])
            stream.write(json.dumps(dict(
                id=row['id'], video_path=path, question=row['question'], answer=row['answer'],
                choices=row['choices'], right_answer=row['right_answer'], spans=row.get('spans'),
                prediction=prediction, **mcq, sub_category=row.get('sub_category'), duration=duration,
                method=f'fixed_{args.fixed_window}' if args.fixed_window else f'uhs_depth{len(levels)}',
                answer_windows=windows, num_levels=len(levels), grounding_frames=sum(l['frames'] for l in levels),
                answer_frames=len(system2.get('times', [])), levels=levels, system2=system2, settings=vars(args)),
                ensure_ascii=False) + '\n')
            stream.flush()
            torch.cuda.empty_cache()

    if world > 1:
        dist.barrier()
    if rank == 0:
        merged = {}
        for f in sorted(out.glob('predictions_rank*.jsonl')):
            for line in f.read_text().splitlines():
                record = json.loads(line)
                merged[record['id']] = record
        records = [merged[r['id']] for r in rows if r['id'] in merged]
        (out / 'predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
        write_inspect(records, out)
        print(json.dumps(summarize(records, out)))
    if world > 1:
        dist.destroy_process_group()


def summarize(records, out):
    n = len(records) or 1
    answered = [r for r in records if r.get('correct') is not None]
    summary = dict(
        questions=len(records),
        accuracy=round(sum(r['correct'] for r in answered) / len(answered), 4) if answered else None,
        mean_grounding_frames=round(sum(r['grounding_frames'] for r in records) / n, 1),
        mean_answer_window_s=round(sum(sum(b - a for a, b in r['answer_windows']) for r in records) / n, 1),
        mean_seconds=dict(
            decode=round(sum(sum(l['decode_s'] for l in r['levels']) + r['system2']['decode_s'] for r in records) / n, 2),
            ground=round(sum(sum(l['ground_s'] for l in r['levels']) for r in records) / n, 2),
            answer=round(sum(r['system2']['answer_s'] for r in records) / n, 2)),
        mean_gpu_seconds=dict(  # forward passes only (no decoding / preprocessing); older runs lack these fields
            system1=round(sum(l.get('encode_s', 0) + l.get('forward_s', 0) for r in records for l in r['levels']) / n, 3),
            system2=round(sum(r['system2'].get('generate_s', 0) for r in records) / n, 3)),
        predictions=str((out / 'predictions.jsonl').resolve()), inspect=str((out / 'inspect.md').resolve()))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


def write_inspect(records, out):
    md = [f'# UHS: {len(records)} questions\n',
          'Each level: probability sparkline over its cells (▁ low … █ high), `^` = the next region (smallest stretch '
          'holding the --mass share of the probability). Regions are VideoJev predictions, not ground truth.\n']
    for k, r in enumerate(records, 1):
        windows = ', '.join(f'{mmss(a)}–{mmss(b)}' for a, b in r['answer_windows']) or 'none (blind)'
        md += [f'\n---\n\n## {k}. `{r["id"]}`: `{Path(r["video_path"]).name}` ({mmss(r["duration"])})\n',
               f'**Q:** {r["question"]}  ', f'**GT:** {r.get("right_answer")} {r["answer"]}  ',
               f'**Prediction:** {r["prediction"]}  ', f'**Clue:** {r.get("spans")}  ',
               f'**Qwen window:** {windows} ({r["answer_frames"]} frames)\n']
        if not r['levels']:
            continue
        md += ['| level | span | frames | cell | region | confidence | peak p |', '|---|---|---|---|---|---|---|']
        for l in r['levels']:
            md.append(f'| {l["depth"]} | {mmss(l["span"][0])}–{mmss(l["span"][1])} | {l["frames"]} | {l["cell"]:.1f} s | '
                      f'{mmss(l["window"][0])}–{mmss(l["window"][1])} | {l["confidence"]:.2f} | {l["peak"]:.2f} |')
        md.append('\n```')
        for l in r['levels']:
            bars = ''.join(BARS[min(7, int(p * 8))] for p in l['probabilities'])
            marks = ''.join('^' if l['window_cells'][0] <= i <= l['window_cells'][1] else ' '
                            for i in range(len(l['probabilities'])))
            md += [f'L{l["depth"]} {bars}', f'   {marks.rstrip()}']
        md.append('```')
    (out / 'inspect.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()

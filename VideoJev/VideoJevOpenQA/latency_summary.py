"""GPU forward latency of UHS (System 1 + System 2) from a hierarchical_videosiah.py run.

Only the timers around the GPU passes are counted: VideoJev vision encode + forward at every grounding level
(System 1) and Qwen generate (System 2). Frame decoding and CPU preprocessing are left out. The first
--warmup questions in processing order (CUDA kernel autotuning, allocator growth) are dropped.

Usage: python VideoJevOpenQA/latency_summary.py OUT [--warmup 2]
Writes OUT/latency.json and OUT/latency.md and prints the markdown.
"""
import argparse
import json
from pathlib import Path
import statistics


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return dict(n=0)
    return dict(n=len(xs), mean=round(statistics.mean(xs), 3), median=round(statistics.median(xs), 3),
                p90=round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 3), min=round(xs[0], 3), max=round(xs[-1], 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out')
    parser.add_argument('--warmup', type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)

    # Shards are written in processing order, so the warmup questions are the first lines of each shard.
    timed = []
    for shard in sorted(out.glob('predictions_rank*.jsonl')):
        records = [json.loads(l) for l in shard.read_text().splitlines()]
        timed += records[args.warmup:]
    if not timed:
        raise SystemExit(f'no timed questions in {out} (fewer than --warmup {args.warmup} per shard?)')
    if any('forward_s' not in l for r in timed for l in r['levels']) or \
            any('generate_s' not in r['system2'] for r in timed):
        raise SystemExit('records lack GPU timers: rerun with the current hierarchical_videosiah.py')

    rows, depth = [], {}
    for r in timed:
        s1 = sum(l['encode_s'] + l['forward_s'] for l in r['levels'])
        s2 = r['system2']['generate_s']
        rows.append(dict(id=r['id'], duration=r['duration'], correct=r.get('correct'), system1=s1, system2=s2,
                         total=s1 + s2, levels=[(l['frames'], l['tokens'], l['encode_s'], l['forward_s'])
                                                for l in r['levels']],
                         s2_tokens=r['system2']['input_tokens']))
        for l in r['levels']:
            d = depth.setdefault(l['depth'], dict(frames=[], tokens=[], encode=[], forward=[]))
            d['frames'].append(l['frames']); d['tokens'].append(l['tokens'])
            d['encode'].append(l['encode_s']); d['forward'].append(l['forward_s'])

    settings = timed[0]['settings']
    summary = dict(
        out=str(out.resolve()), questions_timed=len(rows), warmup_dropped_per_shard=args.warmup,
        settings={k: settings.get(k) for k in ('checkpoint', 'answer_model', 'frames', 'level_frames', 'max_depth', 'mass',
                                                'context', 'answer_frames', 'min_answer_window')},
        seconds=dict(system1=stats([r['system1'] for r in rows]), system2=stats([r['system2'] for r in rows]),
                     total=stats([r['total'] for r in rows])),
        per_level={d: dict(mean_frames=round(statistics.mean(v['frames']), 1),
                           mean_tokens=round(statistics.mean(v['tokens'])),
                           encode=stats(v['encode']), forward=stats(v['forward']))
                   for d, v in sorted(depth.items())},
        system2_mean_input_tokens=round(statistics.mean(r['s2_tokens'] for r in rows)))
    (out / 'latency.json').write_text(json.dumps(summary, indent=1) + '\n')

    s = summary['seconds']
    md = [f'# UHS GPU forward latency: {len(rows)} questions ({args.warmup} warmup dropped per GPU)\n',
          f'`{summary["settings"]}`\n',
          'Seconds per question, GPU passes only (no frame decoding, no CPU preprocessing).\n',
          '| | mean | median | p90 | min | max |', '|---|---|---|---|---|---|']
    for name, key in [('System 1 (VideoJev, all levels)', 'system1'), ('System 2 (Qwen generate)', 'system2'),
                      ('**Total**', 'total')]:
        x = s[key]
        md.append(f'| {name} | {x["mean"]} | {x["median"]} | {x["p90"]} | {x["min"]} | {x["max"]} |')
    md += ['\n| level | mean frames | mean visual tokens | encode mean | forward mean |', '|---|---|---|---|---|']
    for d, v in summary['per_level'].items():
        md.append(f'| {d} | {v["mean_frames"]} | {v["mean_tokens"]} | {v["encode"]["mean"]} | {v["forward"]["mean"]} |')
    md += [f'\nSystem 2 mean input tokens: {summary["system2_mean_input_tokens"]}\n',
           '| id | video (s) | correct | S1 levels: frames/encode/forward | S1 | S2 | total |',
           '|---|---|---|---|---|---|---|']
    for r in rows:
        lv = ' · '.join(f'{f}f/{e:.2f}/{fw:.2f}' for f, _, e, fw in r['levels'])
        md.append(f'| {r["id"]} | {r["duration"]:.0f} | {r["correct"]} | {lv} | {r["system1"]:.2f} | '
                  f'{r["system2"]:.2f} | {r["total"]:.2f} |')
    text = '\n'.join(md) + '\n'
    (out / 'latency.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()

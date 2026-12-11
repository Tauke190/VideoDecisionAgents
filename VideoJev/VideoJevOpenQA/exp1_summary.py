"""Experiment 1 table: MCQ accuracy and cost of every evidence-acquisition method on the same questions.

Columns
  acc          System 2 (answerer) multiple-choice accuracy (95% Wilson interval)
  vs UHS       questions UHS gets right and the method gets wrong / the reverse, with the exact
               two-sided McNemar p-value (paired, same questions)
  clue hit     share of questions where at least one frame Qwen sees falls inside a clue span
  mIoU         tIoU of the windows given to Qwen vs the clue spans (uniform = whole video)
  Qwen frames  mean frames given to Qwen; Qwen tokens = mean prompt length
  VJ calls / VJ frames / VJ tokens   mean VideoJev grounding calls, frames and visual tokens
  s / q        mean wall time per question (decode + grounding + answer)

Usage: python VideoJevOpenQA/exp1_summary.py VideoJevOpenQA/runs/exp1_cgbench_v50_s0
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cgbench_qa import metrics  # noqa: E402

ORDER = ['blind', 'uniform16', 'uniform32', 'uniform64', 'top1', 'dense256', 'dense512', 'uhs', 'oracle32']
NAMES = dict(blind='Blind (no video)', uniform16='Uniform-16', uniform32='Uniform-32', uniform64='Uniform-64',
             top1='VideoJev Top-1', dense256='Dense VideoJev-256', dense512='Dense VideoJev-512', uhs='UHS',
             oracle32='Oracle clue-32')


def wilson(k, n, z=1.96):
    if n == 0:
        return 0., 0.
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def frame_hit(times, spans):
    return float(any(a <= t <= b for t in times for a, b in spans))


def main():
    run = Path(sys.argv[1])
    methods = {}
    for d in sorted(run.iterdir()):
        f = d / 'predictions.jsonl'
        if d.is_dir() and f.exists():
            methods[d.name] = {r['id']: r for r in map(json.loads, f.read_text().splitlines())}
    names = sorted(methods, key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER))
    common = set.intersection(*(set(v) for v in methods.values()))
    ids = sorted(common)
    n = len(ids)
    missing = {m: len(methods[m]) - n for m in names if len(methods[m]) != n}
    uhs = methods.get('uhs')

    rows, res = [], {}
    for m in names:
        P = [methods[m][i] for i in ids]
        correct = [bool(p.get('correct')) for p in P]
        k = sum(correct)
        lo, hi = wilson(k, n)
        iou = [metrics(p['answer_windows'], p['spans'])['iou'] for p in P]
        hit = [frame_hit(p['system2'].get('times', []), p['spans']) for p in P]
        tokens = [sum(math.prod(l['grid']) // 4 for l in p['levels']) for p in P]
        secs = [sum(l['decode_s'] + l['ground_s'] for l in p['levels']) + p['system2']['decode_s']
                + p['system2']['answer_s'] for p in P]
        r = dict(acc=k / n, acc_ci=[lo, hi], correct=k, clue_hit=sum(hit) / n, miou=sum(iou) / n,
                 qwen_frames=sum(p['answer_frames'] for p in P) / n,
                 qwen_tokens=sum(p['system2']['input_tokens'] for p in P) / n,
                 vj_calls=sum(p['num_levels'] for p in P) / n,
                 vj_frames=sum(p['grounding_frames'] for p in P) / n, vj_tokens=sum(tokens) / n,
                 seconds=sum(secs) / n, unparsed=sum(p.get('pred_letter') is None for p in P))
        if uhs and m != 'uhs':
            u = [bool(uhs[i].get('correct')) for i in ids]
            b = sum(x and not y for x, y in zip(u, correct))
            c = sum(y and not x for x, y in zip(u, correct))
            r.update(uhs_only=b, method_only=c, mcnemar_p=mcnemar(b, c))
        res[m] = r
        vs = f'{r["uhs_only"]}/{r["method_only"]} (p={r["mcnemar_p"]:.2f})' if 'uhs_only' in r else '-'
        rows.append(f'| {NAMES.get(m, m)} | {100 * r["acc"]:.1f} [{100 * lo:.0f}, {100 * hi:.0f}] | {vs} | '
                    f'{100 * r["clue_hit"]:.0f} | {100 * r["miou"]:.1f} | {r["qwen_frames"]:.1f} | '
                    f'{r["qwen_tokens"]:.0f} | {r["vj_calls"]:.2f} | {r["vj_frames"]:.0f} | '
                    f'{r["vj_tokens"]:.0f} | {r["seconds"]:.1f} |')

    first = methods[names[0]]
    bench = {'cgbench': 'CG-Bench', 'lvbench': 'LVBench'}.get(ids[0].split('/')[0], ids[0].split('/')[0]) if ids else '?'
    videos = len({first[i]['video_path'] for i in ids})
    answerer = ', '.join(sorted({p['settings'].get('answer_model', '?') for v in methods.values() for p in v.values()
                                 if p.get('prediction') is not None})) or '?'
    md = [f'# Experiment 1: is hierarchical refinement necessary? ({n} {bench} questions, {videos} videos)\n',
          f'Same answerer ({answerer}), MCQ prompt and greedy decoding for all methods. '
          '"vs UHS" = UHS-only correct / method-only correct, exact McNemar p.\n',
          '| method | acc % [95% CI] | vs UHS | clue hit % | mIoU % | Qwen frames | Qwen tokens | '
          'VJ calls | VJ frames | VJ tokens | s / q |',
          '|---|---|---|---|---|---|---|---|---|---|---|', *rows]
    if missing:
        md += ['', f'Only questions finished by every method are scored; extra rows ignored: {missing}']
    print('\n'.join(md))
    (run / 'exp1.md').write_text('\n'.join(md) + '\n')
    (run / 'exp1.json').write_text(json.dumps(dict(questions=n, methods=res), indent=1) + '\n')


if __name__ == '__main__':
    main()

"""Averages of the System 1 efficiency metrics over the 50 LVBench questions of run50.sh -> out50/report.md, report.json,
per_question.csv.

LoopSeek caches frame features per video: 50 questions come from 43 videos, so a later question on an already-seen video
re-encodes fewer frames. UHS has no cache. Rows marked "cold" put LoopSeek on UHS's footing (every requested frame
encoded): ViT FLOPs = encoder_frames x the measured ViT FLOPs per frame, ViT seconds = encoder_frames x the measured
seconds per encoded frame. The "as run" rows are what the process really spent.
"""
import csv
import json
import re
import statistics
from pathlib import Path

S = Path(__file__).resolve().parent
O = S / 'out50'
ROOT = S.parent
T = 1e12


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def segments(name):
    """Per-question segments of a run, from its stream (written as it goes, so it survives a killed process)."""
    return [s for s in jl(O / f'{name}.json.segments.jsonl') if s['lm_calls'] > 0]


def uhs_latency():
    """(id -> prediction record, id -> segment) of the UHS timed run and its resumed remainder (uhs256_latency_rest)."""
    recs, segs = {}, {}
    for name in ('uhs256_latency', 'uhs256_latency_rest'):
        if (O / name).exists():
            rs = jl(O / f'{name}/predictions_rank0.jsonl')
            ss = segments(name)
            for r, sg in zip(rs, ss):  # segments end in processing order, like the shard lines
                recs[num(r['id'])], segs[num(r['id'])] = r, sg
    return recs, segs


def num(q):
    return re.split('[:/]', q)[-1]


def tf(seg, comp, kind='total'):
    return seg['flops'].get(comp, {}).get(kind, 0.) / T


def uhs_rows():
    flops = segments('uhs256_flops')
    recs = jl(O / 'uhs256_flops/predictions_rank0.jsonl')
    assert len(flops) == len(recs), (len(flops), len(recs))
    lat, lat_seg = uhs_latency()
    hybrid = {num(r['id']): r for r in jl(ROOT / 'VideoJev/VideoJevOpenQA/runs/UHS_vs_DenseVideoJev/uhs256/hybrid/predictions.jsonl')}
    rows = {}
    for seg, rec in zip(flops, recs):
        q = num(rec['id'])
        L = lat[q]['levels']
        enc, fwd = sum(l['encode_s'] for l in L), sum(l['forward_s'] for l in L)
        rows[q] = dict(
            duration_s=rec['duration'], frames_vit=sum(l['frames'] for l in rec['levels']),
            visual_tokens=sum(l['grid'][0] * l['grid'][1] * l['grid'][2] // 4 for l in rec['levels']),
            lm_calls=seg['lm_calls'], lm_tokens=seg['lm_tokens'],
            tf_vit=tf(seg, 'vision'), tf_vit_cold=tf(seg, 'vision'), tf_lm=tf(seg, 'lm'),
            tf_lm_dense=tf(seg, 'lm', 'dense'), tf_lm_attn=tf(seg, 'lm', 'attention'),
            tf_lm_gdn=tf(seg, 'lm', 'gated_deltanet'), tf_other=tf(seg, 'other'),
            s_vit=enc, s_vit_cold=enc, s_lm=fwd,
            s_cpu=sum(l['decode_s'] + l['ground_s'] for l in L) - enc - fwd,
            peak_gb=lat_seg[q]['peak_cuda_mem_gb'],
            correct=hybrid.get(q, {}).get('correct'))
        rows[q]['tf_total'] = rows[q]['tf_vit'] + rows[q]['tf_lm'] + rows[q]['tf_other']
        rows[q]['tf_total_cold'] = rows[q]['tf_total']
    return rows


def loopseek_rows():
    def by_question(name):  # one RunnerV3.run per question (--batch-questions 1), in results.jsonl order
        segs, order = segments(name), [num(r['sample_id']) for r in jl(O / f'{name}/results.jsonl')]
        assert len(segs) == len(order), (name, len(segs), len(order))
        return dict(zip(order, segs))
    flops, lat = by_question('loopseek_flops'), by_question('loopseek_latency')
    res = {num(r['sample_id']): r for r in jl(O / 'loopseek_latency/results.jsonl')}
    res_f = {num(r['sample_id']): r for r in jl(O / 'loopseek_flops/results.jsonl')}
    man = {num(r['sample_id']): r for r in jl(S / 'manifests/lvbench_q1233/warm_sample50.jsonl')}
    warm = num(sorted(man.values(), key=lambda r: r['sample_id'])[0]['sample_id'])
    qs = sorted(q for q in res if q != warm)
    # ViT cost of one encoded frame (fixed 256x256 image -> 256 patches), from all questions together
    patches = sum(flops[q]['vision_patches'] for q in qs)
    tf_per_patch = sum(tf(flops[q], 'vision') for q in qs) / patches
    enc_s = [c for q in qs for c in lat[q]['timed']['src.video.assets:QwenVisionEncoder.encode']]
    s_per_frame = sum(c['s'] for c in enc_s) / sum(c['n'] for c in enc_s)
    rows = {}
    for q in qs:
        f, r = flops[q], res[q]
        n = r['cost']['encoder_frames']
        enc = sum(c['s'] for c in lat[q]['timed']['src.video.assets:QwenVisionEncoder.encode'])
        rows[q] = dict(
            duration_s=man[q]['duration'], frames_vit=n, frames_vit_as_run=f['vision_patches'] // 256,
            visual_tokens=n * 64, lm_calls=f['lm_calls'], lm_tokens=f['lm_tokens'],
            tf_vit=tf(f, 'vision'), tf_vit_cold=n * 256 * tf_per_patch, tf_lm=tf(f, 'lm'),
            tf_lm_dense=tf(f, 'lm', 'dense'), tf_lm_attn=tf(f, 'lm', 'attention'),
            tf_lm_gdn=tf(f, 'lm', 'gated_deltanet'), tf_other=tf(f, 'other'),
            s_vit=enc, s_vit_cold=n * s_per_frame, s_lm=r['seconds']['policy'], s_cpu=r['seconds']['env'] - enc,
            peak_gb=lat[q]['peak_cuda_mem_gb'], correct=r['correct'],
            decisions=len(r['actions']), same_actions=r['actions'] == res_f[q]['actions'])
        rows[q]['tf_total'] = rows[q]['tf_vit'] + rows[q]['tf_lm'] + rows[q]['tf_other']
        rows[q]['tf_total_cold'] = rows[q]['tf_vit_cold'] + rows[q]['tf_lm'] + rows[q]['tf_other']
    return rows, dict(tf_per_frame=256 * tf_per_patch, s_per_frame=s_per_frame)


def stats(rows, key):
    xs = [r[key] for r in rows.values() if r.get(key) is not None]
    xs = [float(x) for x in xs]
    return dict(mean=statistics.mean(xs), median=statistics.median(xs), min=min(xs), max=max(xs), n=len(xs))


def main():
    u = uhs_rows()
    l, const = loopseek_rows()
    common = sorted(set(u) & set(l), key=int)
    u, l = {q: u[q] for q in common}, {q: l[q] for q in common}
    metrics = [
        ('frames_vit', 'frames encoded by the ViT (requested)', '{:.0f}'),
        ('visual_tokens', 'visual tokens produced', '{:,.0f}'),
        ('lm_calls', 'LM forward calls', '{:.1f}'),
        ('lm_tokens', 'LM tokens processed (sum over calls)', '{:,.0f}'),
        ('tf_vit_cold', 'TFLOPs: ViT (cold, every requested frame encoded)', '{:,.1f}'),
        ('tf_lm', 'TFLOPs: LM', '{:,.1f}'),
        ('tf_lm_dense', '  of which linear layers', '{:,.1f}'),
        ('tf_lm_attn', '  of which full attention (8 layers)', '{:,.1f}'),
        ('tf_lm_gdn', '  of which Gated DeltaNet cores (est.)', '{:,.1f}'),
        ('tf_other', 'TFLOPs: other (heads, LoRA folding)', '{:,.1f}'),
        ('tf_total_cold', '**TFLOPs: System 1 total (cold)**', '**{:,.0f}**'),
        ('tf_total', 'TFLOPs: System 1 total (as run, LoopSeek reusing cached frames)', '{:,.0f}'),
        ('s_vit_cold', 'GPU s: ViT encode (cold)', '{:.1f}'),
        ('s_lm', 'GPU s: LM (UHS forwards; LoopSeek policy decisions)', '{:.1f}'),
        ('s_cpu', 'CPU s: frame decoding / preprocessing', '{:.1f}'),
        ('peak_gb', 'peak GPU memory (GB)', '{:.1f}'),
    ]
    for rows in (u, l):
        for r in rows.values():
            r['s_s1_cold'] = r['s_vit_cold'] + r['s_lm']
    metrics.insert(15, ('s_s1_cold', '**System 1 compute s (ViT cold + LM)**', '**{:.1f}**'))
    out = dict(questions=common, uhs={k: stats(u, k) for k, *_ in metrics}, loopseek={k: stats(l, k) for k, *_ in metrics},
               loopseek_constants=const)
    md = [f'# System 1 efficiency, {len(common)} LVBench questions (1 × RTX A5000 per System 1)', '',
          'Mean per question, median in brackets. UHS-256 = VideoJev-4B 256→128→64; LoopSeek = OneJev-4B + 3 LoRA roles, '
          'paper settings. Both hand 32 frames to System 2.', '',
          '| metric | UHS-256 | LoopSeek | LoopSeek / UHS |', '|---|---|---|---|']
    for k, label, f in metrics:
        a, b = out['uhs'][k], out['loopseek'][k]
        md.append(f'| {label} | {f.format(a["mean"])} ({f.format(a["median"]).strip("*")}) | '
                  f'{f.format(b["mean"])} ({f.format(b["median"]).strip("*")}) | {b["mean"] / a["mean"]:.2f}× |'
                  if a['mean'] else f'| {label} | {f.format(a["mean"])} | {f.format(b["mean"])} | – |')
    acc_u = sum(bool(r['correct']) for r in u.values()) / len(u)
    acc_l = sum(bool(r['correct']) for r in l.values()) / len(l)
    cheaper = sum(l[q]['tf_total_cold'] < u[q]['tf_total_cold'] for q in common)
    md += ['', f'- Accuracy on these questions (reference; System 2 differs: UHS hybrid answerer, LoopSeek its own 32 frames): '
               f'UHS-256 {acc_u:.0%}, LoopSeek {acc_l:.0%}.',
           f'- LoopSeek needs fewer System 1 FLOPs than UHS-256 on {cheaper}/{len(common)} questions (cold).',
           f'- Range of total TFLOPs (cold): UHS-256 {out["uhs"]["tf_total_cold"]["min"]:,.0f}–{out["uhs"]["tf_total_cold"]["max"]:,.0f}, '
           f'LoopSeek {out["loopseek"]["tf_total_cold"]["min"]:,.0f}–{out["loopseek"]["tf_total_cold"]["max"]:,.0f}.',
           f'- LoopSeek frames encoded: {out["loopseek"]["frames_vit"]["min"]:.0f}–{out["loopseek"]["frames_vit"]["max"]:.0f}; '
           f'UHS-256: {out["uhs"]["frames_vit"]["min"]:.0f}–{out["uhs"]["frames_vit"]["max"]:.0f}.',
           f'- LoopSeek reruns took the same actions as its FLOP-counted run on '
           f'{sum(r["same_actions"] for r in l.values())}/{len(l)} questions.']
    (O / 'report.md').write_text('\n'.join(md) + '\n')
    (O / 'report.json').write_text(json.dumps(out, indent=1))
    keys = sorted({k for r in list(u.values()) + list(l.values()) for k in r})
    with open(O / 'per_question.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['system', 'question'] + keys)
        for name, rows in (('uhs256', u), ('loopseek', l)):
            for q in common:
                w.writerow([name, q] + [rows[q].get(k) for k in keys])
    print('\n'.join(md))


if __name__ == '__main__':
    main()

"""System 1 efficiency of UHS-256 (VideoJev-4B) vs LoopSeek (OneJev-4B + LoRA roles) on one LVBench question.

Reads the four runs of run.sh (FLOP-counted run + warm latency run per system) and writes out/report.md / report.json.
"""
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'out'
QID = '1233'
T = 1e12


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def uhs():
    flops = json.load(open(OUT / 'uhs256_flops.json'))
    lat = json.load(open(OUT / 'uhs256_latency.json'))
    rec = [r for r in jl(OUT / 'uhs256_latency/predictions_rank0.jsonl') if r['id'] == f'lvbench/{QID}'][0]
    levels = rec['levels']
    gpu_enc = sum(l['encode_s'] for l in levels)
    gpu_fwd = sum(l['forward_s'] for l in levels)
    prep = sum(l['ground_s'] for l in levels) - gpu_enc - gpu_fwd
    decode = sum(l['decode_s'] for l in levels)
    return dict(
        name='UHS-256 (VideoJev-4B, 256→128→64)', duration=rec['duration'], flops=flops,
        frames_vit=sum(l['frames'] for l in levels), frames_decoded=sum(l['frames'] for l in levels),
        patches_per_frame=flops['vision_patches'] / sum(l['frames'] for l in levels),
        visual_tokens=sum(l['grid'][0] * l['grid'][1] * l['grid'][2] // 4 for l in levels),
        lm_calls=flops['lm_calls'], lm_tokens=flops['lm_tokens'], lm_tokens_max=flops['lm_tokens_max_call'],
        decisions=f"{len(levels)} zoom levels (1 LM forward each)",
        gpu_vit_s=gpu_enc, gpu_lm_s=gpu_fwd, cpu_prep_s=prep, decode_s=decode,
        peak_gb=lat['peak_cuda_mem_gb'],
        final=levels[-1]['window'],
        levels=[dict(frames=l['frames'], span=l['span'], window=l['window'], grid=l['grid'],
                     tokens=l['grid'][0] * l['grid'][1] * l['grid'][2] // 4, sampling_s=(l['span'][1] - l['span'][0]) / l['frames'],
                     encode_s=l['encode_s'], forward_s=l['forward_s'], decode_s=l['decode_s']) for l in levels])


def loopseek():
    flops = json.load(open(OUT / 'loopseek_flops.json'))
    lat = json.load(open(OUT / 'loopseek_latency.json'))
    results = jl(OUT / 'loopseek_latency/results.jsonl')
    res = [r for r in results if r['sample_id'] == f'lvbench:{QID}'][0]
    traj = [t for t in jl(OUT / 'loopseek_latency/trajectories.jsonl') if t['sample_id'] == f'lvbench:{QID}'][0]
    # encoder calls run in question order (sample_id order, one question at a time): drop the warm-up's frames
    calls = list(lat['timed_calls'].values())[0]
    warm = sum(r['cost']['encoder_frames'] for r in results if r['sample_id'] < res['sample_id'])
    seen, enc = 0, 0.
    for c in calls:
        if seen >= warm:
            enc += c['s']
        seen += c['n']
    kinds = Counter(d['decision_type'] for d in traj['decisions'])
    return dict(
        name='LoopSeek (OneJev-4B + 3 LoRA roles)', duration=traj['summary'].get('duration') or None, flops=flops,
        frames_vit=res['cost']['encoder_frames'], frames_decoded=res['cost']['encoder_frames'],
        patches_per_frame=flops['vision_patches'] / res['cost']['encoder_frames'],
        visual_tokens=res['cost']['encoder_frames'] * 64,
        lm_calls=flops['lm_calls'], lm_tokens=flops['lm_tokens'], lm_tokens_max=flops['lm_tokens_max_call'],
        decisions=f"{len(traj['decisions'])} decisions (" + ', '.join(f'{v} {k}' for k, v in kinds.items()) + ')',
        gpu_vit_s=enc, gpu_lm_s=res['seconds']['policy'], cpu_prep_s=None, decode_s=res['seconds']['env'] - enc,
        peak_gb=lat['peak_cuda_mem_gb'], actions=res['actions'], evidence=res['selected_times'],
        searched=traj['summary']['searched'], inspected=traj['summary']['frames_inspected'])


def row(label, a, b, fmt):
    return f'| {label} | {fmt(a)} | {fmt(b)} |'


def main():
    u, l = uhs(), loopseek()
    tf = lambda s, c, k=None: (s['flops']['flops'].get(c, {}).get(k or 'total', 0.)) / T
    lines = [f'# System 1 efficiency on LVBench question {QID} (53-min video, 1 × RTX A5000)', '',
             f'| metric | {u["name"]} | {l["name"]} |', '|---|---|---|']
    add = lambda *r: lines.append(row(*r))
    add('frames decoded + encoded by the ViT', u['frames_vit'], l['frames_vit'], str)
    add('ViT patches per frame', u['patches_per_frame'], l['patches_per_frame'], lambda x: f'{x:.0f}')
    add('visual tokens produced', u['visual_tokens'], l['visual_tokens'], lambda x: f'{x:,}')
    add('LM forward calls', u['lm_calls'], l['lm_calls'], str)
    add('LM tokens processed (sum over calls)', u['lm_tokens'], l['lm_tokens'], lambda x: f'{x:,}')
    add('longest LM call (tokens)', u['lm_tokens_max'], l['lm_tokens_max'], lambda x: f'{x:,}')
    add('search steps', u['decisions'], l['decisions'], str)
    for comp, label in (('vision', 'ViT'), ('lm', 'LM'), ('other', 'other (heads, LoRA folding)')):
        add(f'TFLOPs: {label}', tf(u, comp), tf(l, comp), lambda x: f'{x:,.1f}')
    for k, label in (('dense', 'LM linear layers'), ('attention', 'LM full attention (8 layers)'),
                     ('gated_deltanet', 'LM Gated DeltaNet cores (24 layers, est.)')):
        add(f'  of which {label}', tf(u, 'lm', k), tf(l, 'lm', k), lambda x: f'{x:,.1f}')
    add('**TFLOPs: System 1 total**', u['flops']['total_flops'] / T, l['flops']['total_flops'] / T, lambda x: f'**{x:,.0f}**')
    add('TFLOPs per explored frame', u['flops']['total_flops'] / T / u['frames_vit'],
        l['flops']['total_flops'] / T / l['frames_vit'], lambda x: f'{x:.2f}')
    add('GPU s: ViT encode', u['gpu_vit_s'], l['gpu_vit_s'], lambda x: f'{x:.1f}')
    add('GPU s: LM (UHS: forwards; LoopSeek: all policy decisions)', u['gpu_lm_s'], l['gpu_lm_s'], lambda x: f'{x:.1f}')
    add('**System 1 compute s (ViT + LM)**', u['gpu_vit_s'] + u['gpu_lm_s'], l['gpu_vit_s'] + l['gpu_lm_s'],
        lambda x: f'**{x:.1f}**')
    add('CPU s: frame decoding (+ LoopSeek env bookkeeping)', u['decode_s'] + u['cpu_prep_s'], l['decode_s'],
        lambda x: f'{x:.1f}')
    add('peak GPU memory, System 1 GPU (GB)', u['peak_gb'], l['peak_gb'], lambda x: f'{x:.1f}')
    add('frames handed to System 2', 32, 32, str)
    lines += ['', '## UHS levels', '', '| level | span (s) | frames | one frame every | visual tokens | ViT s | LM s | final region |',
              '|---|---|---|---|---|---|---|---|']
    for i, v in enumerate(u['levels']):
        lines.append(f'| {i} | {v["span"][0]:.0f}–{v["span"][1]:.0f} | {v["frames"]} | {v["sampling_s"]:.1f} s | '
                     f'{v["tokens"]:,} | {v["encode_s"]:.2f} | {v["forward_s"]:.2f} | {v["window"][0]:.0f}–{v["window"][1]:.0f} |')
    lines += ['', '## LoopSeek search', '', 'windows: ' + ' → '.join(f'{s["start"]:.0f}–{s["end"]:.0f}' for s in l['searched']),
              f'evidence frames: {l["evidence"][0]:.0f}–{l["evidence"][-1]:.0f} s ({len(l["evidence"])} frames)',
              'actions: ' + ' · '.join(l['actions'])]
    text = '\n'.join(lines) + '\n'
    (OUT / 'report.md').write_text(text)
    (OUT / 'report.json').write_text(json.dumps(dict(uhs=u, loopseek=l), indent=1, default=str))
    print(text)


if __name__ == '__main__':
    main()

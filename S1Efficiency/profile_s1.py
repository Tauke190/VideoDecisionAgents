"""Run a pipeline script in this process with the FLOP counter on, then write the counts.

  python profile_s1.py --out stats.json [--no-count] -- path/to/script.py <its arguments>

The script runs as __main__ from the current directory (which is put on sys.path). --no-count only times the run
(wall seconds and peak CUDA memory), for latency without the counter's Python overhead.
"""
import argparse
import json
import os
import runpy
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def time_method(spec):
    """Wrap module:func or module:Class.method; every call appends {'n': rows of its first tensor argument,
    's': seconds} measured between CUDA syncs (so only the GPU work queued by that call is in it)."""
    import torch
    owner, name = _resolve(spec)
    original, calls = getattr(owner, name), []

    def timed(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = original(*args, **kwargs)
        torch.cuda.synchronize()
        first = next((x for x in list(args) + list(kwargs.values()) if torch.is_tensor(x)), None)
        calls.append(dict(n=int(first.shape[0] * (first.shape[1] if first.dim() == 3 else 1)) if first is not None else None,
                          s=round(time.perf_counter() - start, 5)))
        return out
    setattr(owner, name, timed)
    return calls


def _resolve(spec):
    """module:func or module:Class.method -> (owner, attribute name)."""
    import importlib
    module, qual = spec.split(':')
    owner = importlib.import_module(module)
    *path, name = qual.split('.')
    for p in path:
        owner = getattr(owner, p)
    return owner, name


def _label(ret):
    """sample id of a LoopSeek RunnerV3.run return value (list of trajectories), else None."""
    try:
        t = ret[0]
        for get in (lambda: t.ep.sample['sample_id'], lambda: t.sample_id, lambda: t.ep.sample.sample_id):
            try:
                return get()
            except Exception:
                pass
    except Exception:
        pass
    return None


def segment_on(spec, timings, segments, stream_path):
    """After every call of spec, store what the counter and the timers gathered since the previous boundary."""
    import torch
    import flopcount
    owner, name = _resolve(spec)
    original = getattr(owner, name)
    state = dict(last=flopcount.COUNTER.snapshot(), timed={k: 0 for k in timings})

    def wrapped(*args, **kwargs):
        ret = original(*args, **kwargs)
        now = flopcount.COUNTER.snapshot()
        seg = flopcount.delta(now, state['last'])
        seg['label'] = _label(ret)
        seg['timed'] = {k: v[state['timed'][k]:] for k, v in timings.items()}
        seg['peak_cuda_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        torch.cuda.reset_peak_memory_stats()
        state['last'], state['timed'] = now, {k: len(v) for k, v in timings.items()}
        segments.append(seg)
        with open(stream_path, 'a') as f:
            f.write(json.dumps(seg) + '\n')
        return ret
    setattr(owner, name, wrapped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--no-count', action='store_true')
    parser.add_argument('--time', action='append', default=[],
                        help='module:Class.method to time per call with CUDA syncs (e.g. src.video.assets:QwenVisionEncoder.encode)')
    parser.add_argument('--segment', help='module:func or module:Class.method that ends one question '
                        '(e.g. torch.cuda:empty_cache for UHS, src.rollout.runner_v3:RunnerV3.run for LoopSeek)')
    parser.add_argument('script')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    a = parser.parse_args()
    out = os.path.abspath(a.out)
    import flopcount
    if not a.no_count:
        flopcount.install()
    sys.path.insert(0, os.getcwd())
    timings = {}
    for spec in a.time:
        timings[spec] = time_method(spec)
    segments = []
    if a.segment:
        open(out + '.segments.jsonl', 'w').close()
        segment_on(a.segment, timings, segments, out + '.segments.jsonl')
    sys.argv = [a.script] + [x for x in a.args if x != '--']
    clock = time.perf_counter()
    try:
        runpy.run_path(a.script, run_name='__main__')
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    flopcount.dump(out, dict(counted=not a.no_count, wall_s=round(time.perf_counter() - clock, 2), argv=sys.argv,
                                timed_calls=timings, segments=segments))
    print(f'flop counts -> {out}')


if __name__ == '__main__':
    main()

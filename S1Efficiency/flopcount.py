"""Counts the forward FLOPs a process really spends, split by component (vision tower / language model / other).

Used to compare the System 1 of UHS (VideoJev-4B) and of LoopSeek (OneJev-4B + LoRA roles). Both run the same
Qwen3.5-4B backbone, so one counter serves both.

What is counted (1 multiply-add = 2 FLOPs, forward only):
  * dense ops seen by the PyTorch dispatcher: mm / addmm / bmm / baddbmm / convolution / SDPA, with the formulas
    of torch.utils.flop_counter. This sees every nn.Linear and every F.linear (LoopSeek's LoRA layers call F.linear on
    a merged buffer, which nn.Linear hooks would miss).
  * attention through transformers' AttentionInterface (flash-attn kernels are invisible to the dispatcher): from the
    real query / key lengths, varlen segments (cu_seq_lens) and causality, 4 * head_dim * q_heads per (query, key)
    pair. LoopSeek's shared-prefix attention adds its prefix length. Dispatcher counting is paused inside these calls
    so nothing is counted twice.
  * Gated DeltaNet cores (fla triton kernels, also invisible): an analytic estimate of the chunked delta rule per
    token and value head, 6*dk*dv + 6*C*dk + 4*C*dv (C = 64), or 6*dk*dv for one-token recurrent steps. Its
    projections are ordinary linears and are counted by the dispatcher.
Not counted: elementwise ops, norms, softmax, rotary embeddings (a few % at most), and anything in another process
(System 2 runs in vLLM).

Also recorded: calls and tokens of the language model (padded batch x length), vision patches and frames-as-grids,
peak CUDA memory.
"""
import json
import threading
from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry

COMPONENTS = {'Qwen3_5VisionModel': 'vision', 'Qwen3_5MoeVisionModel': 'vision',
              'Qwen3_5TextModel': 'lm', 'Qwen3_5MoeTextModel': 'lm'}
GDN_CHUNK = 64


class Counter:
    def __init__(self):
        self.flops = defaultdict(lambda: defaultdict(float))   # component -> kind -> flops
        self.stack = []
        self.paused = 0
        self.lm_calls, self.lm_tokens, self.lm_tokens_max = 0, 0, 0
        self.vision_calls, self.vision_patches, self.vision_grids = 0, 0, []
        self.attention_calls = defaultdict(int)

    @property
    def component(self):
        return self.stack[-1] if self.stack else 'other'

    def add(self, kind, value):
        self.flops[self.component][kind] += float(value)

    def snapshot(self):
        return dict(flops={c: dict(k) for c, k in self.flops.items()}, lm_calls=self.lm_calls,
                    lm_tokens=self.lm_tokens, vision_calls=self.vision_calls, vision_patches=self.vision_patches)

    def report(self):
        comp = {c: dict(kinds, total=sum(kinds.values())) for c, kinds in self.flops.items()}
        return dict(
            flops=comp, total_flops=sum(v['total'] for v in comp.values()),
            lm_calls=self.lm_calls, lm_tokens=self.lm_tokens, lm_tokens_max_call=self.lm_tokens_max,
            vision_calls=self.vision_calls, vision_patches=self.vision_patches, vision_grids=self.vision_grids,
            attention_calls=dict(self.attention_calls),
            peak_cuda_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None)


COUNTER = Counter()


def delta(now, before):
    """now - before for two Counter.snapshot()s, with per-component totals."""
    flops = {}
    for c, kinds in now['flops'].items():
        d = {k: v - before['flops'].get(c, {}).get(k, 0.) for k, v in kinds.items()}
        d['total'] = sum(d.values())
        flops[c] = d
    out = {k: now[k] - before[k] for k in ('lm_calls', 'lm_tokens', 'vision_calls', 'vision_patches')}
    return dict(out, flops=flops, total_flops=sum(d['total'] for d in flops.values()))
_MAIN = threading.main_thread()


class DenseMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        packet = func._overloadpacket
        if not COUNTER.paused and packet in flop_registry:
            COUNTER.add('dense', flop_registry[packet](*args, **kwargs, out_val=out))
        return out


def _pairs(query, key, causal, kwargs, name):
    """(query, key) pairs one attention call scores."""
    B, _, S, _ = query.shape
    Sk = key.shape[2]
    if name == 'jev_shared_prefix':  # LoopSeek V2: suffix rows attend to a stored prefix + themselves, causally
        from src.policy.model import _SHARED_CTX
        ctx = _SHARED_CTX['ctx']
        layer = None
        for frame in (ctx.get('flash_kv') or {}, ctx.get('kv') or {}):
            if frame:
                layer = next(iter(frame.values()))
                P = layer[0].shape[1] if frame is ctx.get('flash_kv') else layer[0].shape[2]
                break
        return B * (S * P + S * (S + 1) // 2)
    cu_q, cu_k = kwargs.get('cu_seq_lens_q'), kwargs.get('cu_seq_lens_k')
    if cu_q is None:
        cu_q = kwargs.get('cu_seqlens_q', kwargs.get('cu_seqlens'))
        cu_k = kwargs.get('cu_seqlens_k', cu_q)
    if cu_q is not None:
        lq = (cu_q[1:] - cu_q[:-1]).tolist()
        lk = (cu_k[1:] - cu_k[:-1]).tolist() if cu_k is not None else lq
        return sum(q * (k - q) + q * (q + 1) // 2 if causal else q * k for q, k in zip(lq, lk))
    return B * (S * (Sk - S) + S * (S + 1) // 2 if causal else S * Sk)


def _wrap_attention(name, fn):
    if getattr(fn, '_flops_wrapped', False):
        return fn

    def wrapped(module, query, key, value, *args, **kwargs):
        causal = kwargs.get('is_causal', getattr(module, 'is_causal', True))
        COUNTER.paused += 1
        try:
            out = fn(module, query, key, value, *args, **kwargs)
        finally:
            COUNTER.paused -= 1
        pairs = _pairs(query, key, bool(causal), kwargs, name)
        COUNTER.add('attention', 4 * query.shape[-1] * query.shape[1] * pairs)
        COUNTER.attention_calls[f'{COUNTER.component}:{name}'] += 1
        return out
    wrapped._flops_wrapped = True
    return wrapped


def _patch_attention_interface():
    from transformers.modeling_utils import AttentionInterface
    get_item, get_interface = AttentionInterface.__getitem__, AttentionInterface.get_interface

    def __getitem__(self, key):
        return _wrap_attention(key, get_item(self, key))

    def get_interface_(self, attn_implementation, default):
        return _wrap_attention(attn_implementation or 'eager', get_interface(self, attn_implementation, default))
    AttentionInterface.__getitem__ = __getitem__
    AttentionInterface.get_interface = get_interface_


def _gdn_flops(module, hidden):
    tokens = hidden.shape[0] * hidden.shape[1]
    H, dk, dv = module.num_v_heads, module.head_k_dim, module.head_v_dim
    per = 6 * dk * dv if hidden.shape[1] == 1 else 6 * dk * dv + 6 * GDN_CHUNK * dk + 4 * GDN_CHUNK * dv
    return tokens * H * per


def _enter(module, args, kwargs):
    """Bookkeeping at the start of a patched forward; returns whether a component was pushed."""
    name = type(module).__name__
    if name in GDN_CLASSES:
        x = args[0] if args else kwargs.get('hidden_states')
        COUNTER.add('gated_deltanet', _gdn_flops(module, x))
        return False
    comp = COMPONENTS[name]
    COUNTER.stack.append(comp)
    if comp == 'lm':
        x = kwargs.get('inputs_embeds')
        if x is None:
            x = kwargs.get('input_ids', args[0] if args else None)
        if x is not None:
            n = x.shape[0] * x.shape[1]
            COUNTER.lm_calls += 1
            COUNTER.lm_tokens += n
            COUNTER.lm_tokens_max = max(COUNTER.lm_tokens_max, n)
    else:
        x = args[0] if args else kwargs.get('hidden_states')
        grid = kwargs.get('grid_thw', args[1] if len(args) > 1 else None)
        COUNTER.vision_calls += 1
        COUNTER.vision_patches += int(x.shape[0]) if x is not None else 0
        if grid is not None:
            COUNTER.vision_grids.append([int(v) for v in grid.sum(0).tolist()] + [int(grid.shape[0])])
    return True


GDN_CLASSES = ('Qwen3_5GatedDeltaNet', 'Qwen3_5MoeGatedDeltaNet')


def _patch_forwards():
    import transformers.models.qwen3_5.modeling_qwen3_5 as dense
    for cls_name in ('Qwen3_5TextModel', 'Qwen3_5VisionModel', 'Qwen3_5GatedDeltaNet'):
        cls = getattr(dense, cls_name)
        original = cls.forward

        def forward(self, *args, __original=original, **kwargs):
            if threading.current_thread() is not _MAIN:
                return __original(self, *args, **kwargs)
            pushed = _enter(self, args, kwargs)
            try:
                return __original(self, *args, **kwargs)
            finally:
                if pushed:
                    COUNTER.stack.pop()
        cls.forward = forward


_MODE = None


class _NoGradInference(torch.no_grad):
    """Stands in for torch.inference_mode while counting: Python dispatch modes do not see ops run under
    inference_mode. no_grad runs the same kernels (same results), only without the inference-tensor shortcut."""

    def __init__(self, mode=True):
        super().__init__()


def install():
    """Start counting in this process (call before the models run)."""
    global _MODE
    torch.inference_mode = torch.autograd.inference_mode = torch.autograd.grad_mode.inference_mode = _NoGradInference
    _patch_attention_interface()
    _patch_forwards()
    _MODE = DenseMode()
    _MODE.__enter__()


def dump(path, extra=None):
    report = COUNTER.report()
    report.update(extra or {})
    with open(path, 'w') as f:
        json.dump(report, f, indent=1)
    return report

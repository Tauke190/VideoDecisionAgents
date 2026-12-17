#!/usr/bin/env bash
# System 1 efficiency: UHS-256 (VideoJev-4B, 256 -> 128 -> 64) vs LoopSeek (OneJev-4B + LoRA roles), one LVBench
# question, System 1 on one GPU (GPU, default 0). Per system: one run with the FLOP counter (flopcount.py) and one
# timed run without it, after a warm-up question on another video. LoopSeek starts from an empty feature cache so its
# ViT really runs (UHS has no cache). LoopSeek's System II (vLLM) needs a second GPU (GPU2) but is not measured.
# Then summarize.py -> out/report.md.
#
# Usage: bash S1Efficiency/run.sh            (the manifests in manifests/lvbench_q1233 pick question 1233)
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$S")
GPU=${GPU:-0}
GPU2=${GPU2:-1}
O=$S/out
mkdir -p "$O"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 HF_HOME=${HF_HOME:-/mnt/SSD2/huggingface}

# ---- UHS-256 (settings of runs/UHS_vs_DenseVideoJev/uhs256, System 1 only)
(
  cd "$ROOT/VideoJev"
  source .venv/bin/activate
  source scripts/env.sh
  UHS=(VideoJevOpenQA/hierarchical_videosiah.py --questions data/benchmarks/lvbench/questions.jsonl --ground-only
       --frames 256 --context 65536 --max-depth 3 --mass 0.8)
  rm -rf "$O/uhs256_flops" "$O/uhs256_latency"
  CUDA_VISIBLE_DEVICES=$GPU python "$S/profile_s1.py" --out "$O/uhs256_flops.json" -- \
    "${UHS[@]}" --ids lvbench/1233 --out "$O/uhs256_flops"
  CUDA_VISIBLE_DEVICES=$GPU python "$S/profile_s1.py" --no-count --out "$O/uhs256_latency.json" -- \
    "${UHS[@]}" --ids lvbench/130,lvbench/1233 --out "$O/uhs256_latency"
)

# ---- LoopSeek (paper settings, as runs/lvbench_sample50)
(
  cd "$ROOT/LoopSeek/inference"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$PATH:$PWD/.venv-vllm/bin
  loopseek() {  # name, manifest file, extra profile_s1 args
    local name=$1 file=$2; shift 2
    rm -rf "$O/$name" "$O/features_$name"; mkdir -p "$O/features_$name"
    CUDA_VISIBLE_DEVICES=$GPU,$GPU2 .venv/bin/python "$S/profile_s1.py" "$@" --out "$O/$name.json" -- \
      scripts/run_agent_v3.py --name "$name" --config configs/default.yaml configs/loopseek.yaml configs/two_gpu.yaml \
      --manifest lvbench_q1233 --file "$file" --checkpoint "$PWD/data/policy_set.json" \
      --controller nanojev --localizer nanojev --selector nanojev --verifier nanojev --mode greedy \
      --batch-questions 1 --no-resume --set reader.vllm.python="$PWD/.venv-vllm/bin/python" project.wandb_mode=disabled \
      reader.vllm.gpu_memory_utilization=0.90 reader.vllm.max_model_len=16384 policy.suffix_batch_max=4 \
      policy.static_prefix_cache_max=2 policy.max_shared_tokens_per_forward=2048 \
      paths.features_root="$O/features_$name" paths.manifest_dir="$S/manifests" paths.runs_root="$O" \
      > "$O/$name.log" 2>&1
  }
  loopseek loopseek_flops target.jsonl
  # questions run in sample_id order: the warm-up lvbench:1000 (another video) comes before lvbench:1233
  loopseek loopseek_latency warm_target.jsonl --no-count --time src.video.assets:QwenVisionEncoder.encode
)

python3 "$S/summarize.py"

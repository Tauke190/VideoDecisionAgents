#!/usr/bin/env bash
# System 1 efficiency on the 50 LVBench questions of LoopSeek's runs/lvbench_sample50 (all also in UHS-256's full
# LVBench run). Per-question numbers come from one process per run, split at each question's end (--segment).
#   phase 1 (parallel, FLOPs do not depend on contention): UHS FLOP run on GPU A, LoopSeek FLOP run on GPUs B,C
#   phase 2: UHS timed run alone on GPU A (warm-up lvbench/55 first, dropped)
#   phase 3: LoopSeek timed run alone on GPUs A,B (warm-up lvbench:1055 first, another video, dropped)
# Then summarize50.py -> out50/report.md. Usage: bash S1Efficiency/run50.sh   (GPUS="0 1 2" by default)
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$S")
read -r A B C <<< "${GPUS:-0 1 2}"
O=$S/out50
mkdir -p "$O"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 HF_HOME=${HF_HOME:-/mnt/SSD2/huggingface}
IDS=$(cat "$S/manifests/uhs_sample50_ids.txt")

uhs() {  # name, gpu, ids, extra profile_s1 args
  local name=$1 gpu=$2 ids=$3; shift 3
  (
    cd "$ROOT/VideoJev"
    source .venv/bin/activate
    source scripts/env.sh
    rm -rf "$O/$name"
    CUDA_VISIBLE_DEVICES=$gpu python "$S/profile_s1.py" "$@" --segment torch.cuda:empty_cache --out "$O/$name.json" -- \
      VideoJevOpenQA/hierarchical_videosiah.py --questions data/benchmarks/lvbench/questions.jsonl --ground-only \
      --frames 256 --context 65536 --max-depth 3 --mass 0.8 --ids "$ids" --out "$O/$name" > "$O/$name.log" 2>&1
  )
}

loopseek() {  # name, gpus, manifest file, extra profile_s1 args
  local name=$1 gpus=$2 file=$3; shift 3
  (
    cd "$ROOT/LoopSeek/inference"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$PATH:$PWD/.venv-vllm/bin
    rm -rf "$O/$name" "$O/features_$name"; mkdir -p "$O/features_$name"
    CUDA_VISIBLE_DEVICES=$gpus .venv/bin/python "$S/profile_s1.py" "$@" --segment src.rollout.runner_v3:RunnerV3.run \
      --time src.video.assets:QwenVisionEncoder.encode --out "$O/$name.json" -- \
      scripts/run_agent_v3.py --name "$name" --config configs/default.yaml configs/loopseek.yaml configs/two_gpu.yaml \
      --manifest lvbench_q1233 --file "$file" --checkpoint "$PWD/data/policy_set.json" \
      --controller nanojev --localizer nanojev --selector nanojev --verifier nanojev --mode greedy \
      --batch-questions 1 --no-resume --set reader.vllm.python="$PWD/.venv-vllm/bin/python" project.wandb_mode=disabled \
      reader.vllm.gpu_memory_utilization=0.90 reader.vllm.max_model_len=16384 policy.suffix_batch_max=4 \
      policy.static_prefix_cache_max=2 policy.max_shared_tokens_per_forward=2048 \
      paths.features_root="$O/features_$name" paths.manifest_dir="$S/manifests" paths.runs_root="$O" \
      > "$O/$name.log" 2>&1
  )
}

echo "phase 1 (FLOPs) $(date)"
uhs uhs256_flops "$A" "$IDS" & p1=$!
loopseek loopseek_flops "$B,$C" warm_sample50.jsonl & p2=$!
wait $p1; wait $p2
echo "phase 2 (UHS timed) $(date)"
uhs uhs256_latency "$A" "lvbench/55,$IDS" --no-count
echo "phase 3 (LoopSeek timed) $(date)"
loopseek loopseek_latency "$A,$B" warm_sample50.jsonl --no-count
echo "done $(date)"
python3 "$S/summarize50.py"

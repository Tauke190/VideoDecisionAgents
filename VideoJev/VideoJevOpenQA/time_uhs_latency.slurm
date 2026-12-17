#!/bin/bash
#SBATCH --job-name=uhs_latency
#SBATCH --output=/home/av354855/projects/VideoDecisionAgents/VideoJev/slurmlogs/uhs_latency-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=6
#SBATCH --mem=64G
# GPU forward latency of UHS on LVBench: System 1 (VideoJev-4B, 3 levels 128 -> 64 -> 32 frames, or LEVEL_FRAMES) + System 2
# (Qwen3-VL-8B generate, 32 frames), same settings as the `uhs` method in run_exp1_lvbench.sh.
# Counts the GPU passes only (no frame decoding, no CPU preprocessing), drops WARMUP questions, and writes
# latency.md / latency.json next to the predictions. One GPU, one question at a time.
#
# Runs on one A100 80 GB (-C gmem80, and the job stops if the GPU is not an A100, so numbers stay comparable).
# MODE=combined (default): both models in one process on the one GPU, as deployed.
# MODE=split: System 1 run, then System 2 run (--reuse), one model on the GPU at a time.
# A fresh OUT per job, so timings never mix with a resumed run.
#
# Usage: sbatch VideoJevOpenQA/time_uhs_latency.slurm
#        SAMPLE=100 WARMUP=3 sbatch VideoJevOpenQA/time_uhs_latency.slurm
#        MODE=split sbatch VideoJevOpenQA/time_uhs_latency.slurm
#        LEVEL_FRAMES=256,64,32 sbatch VideoJevOpenQA/time_uhs_latency.slurm   # 256 -> 64 -> 32 (64k context)
#        REQUIRE_GPU=H100 sbatch VideoJevOpenQA/time_uhs_latency.slurm   # another 80 GB card on purpose

module load anaconda3
module load cuda
set -euo pipefail

ROOT=${ROOT:-/home/av354855/projects/VideoDecisionAgents/VideoJev}
cd "$ROOT"
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=${QUESTIONS:-$ROOT/data/benchmarks/lvbench/questions.jsonl}
SAMPLE=${SAMPLE:-50}
SEED=${SEED:-0}
WARMUP=${WARMUP:-2}
MODE=${MODE:-combined}
LEVEL_FRAMES=${LEVEL_FRAMES:-128,64,32}   # VideoJev frames per level; the context follows level 0
case ${LEVEL_FRAMES%%,*} in 512) CONTEXT=98304 ;; 256) CONTEXT=65536 ;; 128) CONTEXT=32768 ;;
  *) echo "no context set for level 0 = ${LEVEL_FRAMES%%,*} frames"; exit 1 ;; esac
TAG=$([ "$LEVEL_FRAMES" = 128,64,32 ] && echo uhs || echo "uhs${LEVEL_FRAMES//,/_}")
OUT=${OUT:-VideoJevOpenQA/runs/latency_${TAG}_${MODE}_s${SAMPLE}_seed${SEED}_job${SLURM_JOB_ID:-local}}
export TQDM_MININTERVAL=60
mkdir -p "$OUT"

echo "Job started at $(date) on $(hostname), MODE=$MODE LEVEL_FRAMES=$LEVEL_FRAMES SAMPLE=$SAMPLE SEED=$SEED WARMUP=$WARMUP -> $OUT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee "$OUT/gpu.txt"
REQUIRE_GPU=${REQUIRE_GPU:-A100}
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$REQUIRE_GPU"; then
  echo "GPU is not $REQUIRE_GPU (see above); latency would not be comparable, stopping"; exit 1
fi

COMMON=(--questions "$QUESTIONS" --sample "$SAMPLE" --seed "$SEED")
S1=(--level-frames "$LEVEL_FRAMES" --mass 0.8 --context "$CONTEXT")
S2=(--answer-frames 32 --min-answer-window 30)
case $MODE in
  combined) python VideoJevOpenQA/hierarchical_videosiah.py "${COMMON[@]}" "${S1[@]}" "${S2[@]}" --out "$OUT" ;;
  split)    python VideoJevOpenQA/hierarchical_videosiah.py "${COMMON[@]}" "${S1[@]}" --ground-only --out "$OUT/ground"
            python VideoJevOpenQA/hierarchical_videosiah.py "${COMMON[@]}" "${S2[@]}" \
              --reuse "$OUT/ground/predictions.jsonl" --out "$OUT" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac 2>&1 | tee -a "$OUT/run.log"

python VideoJevOpenQA/latency_summary.py "$OUT" --warmup "$WARMUP" | tee -a "$OUT/run.log"
echo "latency: $ROOT/$OUT/latency.md"
echo "Job finished at $(date)"

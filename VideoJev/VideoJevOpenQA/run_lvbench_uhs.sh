#!/usr/bin/env bash
# UHS (hierarchical_videosiah.py) on LVBench: VideoJev-4B zoom, then Qwen3.5-4B multiple choice.
# Resumes if rerun with the same OUT and NPROC; use a new OUT when changing settings.
#
# Usage: bash VideoJevOpenQA/run_lvbench_uhs.sh                                   # all 1549 questions
#        OUT=VideoJevOpenQA/runs/lvbench_s50 bash VideoJevOpenQA/run_lvbench_uhs.sh --sample 50
# Extra arguments go straight to hierarchical_videosiah.py.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
OUT=${OUT:-VideoJevOpenQA/runs/lvbench_uhs}
mkdir -p "$OUT"

torchrun --standalone --nproc-per-node="$NPROC" VideoJevOpenQA/hierarchical_videosiah.py \
  --questions data/benchmarks/lvbench/questions.jsonl \
  --frames 128 --max-depth 3 --mass 0.8 --context 32768 \
  --answer-frames 32 --min-answer-window 30 \
  --out "$OUT" "$@" 2>&1 | tee -a "$OUT/run.log"

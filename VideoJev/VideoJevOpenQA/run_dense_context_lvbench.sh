#!/usr/bin/env bash
# Dense VideoJev + context: the matched control for UHS's hybrid answering (run_uhs_schedules_lvbench.sh).
# Reuses exp1's saved Dense-N level-0 distribution (no System 1 rerun) and answers with the same 32-frame split
# as UHS-N hybrid: 16 frames at the 16 highest-scoring cells outside Dense's window + 16 spread over its window.
# UHS-N shares this exact level 0, so the two differ only by what the zoom adds.
#
# Usage: bash VideoJevOpenQA/run_dense_context_lvbench.sh            # dense256 + dense512, all 1549 questions
#        VARIANTS=dense256 LIMIT=3 bash VideoJevOpenQA/run_dense_context_lvbench.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

EXP1=${EXP1:-VideoJevOpenQA/runs/exp1_lvbench_full}
VIDEO_ROOT=${VIDEO_ROOT:-data/benchmarks/lvbench/videos}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
VARIANTS=${VARIANTS:-"dense256 dense512"}
MODEL=${MODEL:-qwen3vl-8b}
OUT=${OUT:-VideoJevOpenQA/runs/UHS_vs_DenseVideoJev}
LIMIT_ARG=(); [ -n "${LIMIT:-}" ] && LIMIT_ARG=(--limit "$LIMIT")
for v in $VARIANTS; do
  echo "=== $v answer: hybrid (16 context + 16 window) $(date)"
  torchrun --standalone --nproc-per-node=$NPROC VideoJevOpenQA/answer_from_windows.py \
    --predictions $EXP1/$v/ground/predictions.jsonl --model $MODEL --input images --frame-long-edge 640 \
    --window hybrid --level-frames 16 --video-root $VIDEO_ROOT "${LIMIT_ARG[@]}" --out $OUT/$v/hybrid${LIMIT:+_limit$LIMIT}
done 2>&1 | tee -a "$OUT/dense_context.log"

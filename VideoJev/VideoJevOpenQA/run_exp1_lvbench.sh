#!/usr/bin/env bash
# Experiment 1 on full LVBench (1549 questions, 103 videos) -- is hierarchical refinement necessary?
# Same as run_exp1_cgbench.sh (same answerer as hierarchical_videosiah.py --answer-model, MCQ prompt, greedy decoding; only the frames
# differ) but on every LVBench question, and without the blind baseline.
#
#   uniform16/32/64  N frames uniformly over the whole video (no VideoJev)
#   top1             flat VideoJev scan, 128 frames (32k ctx), no refinement
#   dense256         flat VideoJev scan, 256 frames (64k ctx)
#   dense512         flat VideoJev scan, 512 frames (98k ctx)
#   uhs              UHS: zoom 3 levels (128 -> 64 -> 32 frames)
#   oracle32         32 frames inside LVBench's time_reference clue spans (upper bound; point clues get
#                    +-1 s, the 2 questions without one fall back to the whole video)
#
# Approximate time on 3 A5000s, all questions: ~29 h total (dense512 ~11 h, dense256 ~6 h, uhs ~5 h).
# Resumes per method if rerun with the same OUT and NPROC.
#
# Usage: bash VideoJevOpenQA/run_exp1_lvbench.sh
#        METHODS="uniform32 uhs" bash VideoJevOpenQA/run_exp1_lvbench.sh
#        SAMPLE=100 bash VideoJevOpenQA/run_exp1_lvbench.sh      # seeded subset, same for every method
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=data/benchmarks/lvbench/questions.jsonl
SAMPLE=${SAMPLE:-}
SEED=${SEED:-0}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
ANSWER_FRAMES=${ANSWER_FRAMES:-32}
MASS=${MASS:-0.8}
MIN_ANSWER_WINDOW=${MIN_ANSWER_WINDOW:-30}
METHODS=${METHODS:-"uniform16 uniform32 uniform64 top1 dense256 dense512 uhs oracle32"}
OUT=${OUT:-VideoJevOpenQA/runs/exp1_lvbench_${SAMPLE:+s${SAMPLE}_seed${SEED}}${SAMPLE:-full}}
mkdir -p "$OUT"
SUBSET=()
[ -n "$SAMPLE" ] && SUBSET=(--sample "$SAMPLE" --seed "$SEED")
echo "LVBench ${SAMPLE:-all} questions, methods: $METHODS -> $OUT" | tee -a "$OUT/run.log"

run() { torchrun --standalone --nproc-per-node=$NPROC VideoJevOpenQA/hierarchical_videosiah.py \
          --questions $QUESTIONS "${SUBSET[@]}" --answer-frames $ANSWER_FRAMES "$@"; }

# VideoJev methods: System 1 alone first (bigger contexts fit without Qwen on the GPU), then Qwen.
grounded() {  # name, then System 1 args
  local name=$1; shift
  run --ground-only --mass $MASS "$@" --out $OUT/$name/ground
  run --reuse $OUT/$name/ground/predictions.jsonl --min-answer-window $MIN_ANSWER_WINDOW --out $OUT/$name
}

for m in $METHODS; do
  echo "=== $m $(date)" | tee -a "$OUT/run.log"
  case $m in
    uniform*) run --fixed-window full --answer-frames ${m#uniform} --out $OUT/$m ;;
    oracle*)  run --fixed-window clue --answer-frames ${m#oracle} --out $OUT/$m ;;
    top1)     grounded top1 --frames 128 --context 32768 --max-depth 1 ;;
    dense256) grounded dense256 --frames 256 --context 65536 --max-depth 1 ;;
    dense512) grounded dense512 --frames 512 --context 98304 --max-depth 1 ;;
    uhs)      grounded uhs --frames 128 --context 32768 --max-depth 3 ;;
    *) echo "unknown method $m"; exit 1 ;;
  esac 2>&1 | tee -a "$OUT/run.log"
done

python VideoJevOpenQA/exp1_summary.py $OUT | tee -a "$OUT/run.log"

#!/usr/bin/env bash
# Denser UHS trees on LVBench, to set against plain VideoJev (exp1's Dense-512 / Dense-256) at the same level 0.
#
#   uhs512   512 -> 256 -> 128 frames (98k context), level 0 == Dense-512 flat scan
#   uhs256   256 -> 128 ->  64 frames (64k context), level 0 == Dense-256 flat scan
#   uhs256_64_32   256 -> 64 -> 32 frames (64k context), level 0 == Dense-256 flat scan (faster zoom)
#
# Only VideoJev's input changes (--level-frames / --context); everything else is the exp1 setup (mass 0.8, max fps 4,
# Qwen3-VL-8B answerer, 32 answer frames, answer window widened to >= 30 s). Level 0 is not recomputed: it is taken
# from exp1's Dense-N grounding (--start-from, same System 1 settings, checked), so UHS-N and Dense-N share the
# identical first pass and differ only by the zoom (levels 1-2). The Dense-N numbers are exp1's own (not rerun).
# Each UHS tree is answered with the hybrid (answer_from_windows.py --window hybrid, the default): 32 frames as
# images, 8 from each upper level outside the window it chose (global context) + 16 in the final interval.
#
# Usage: bash VideoJevOpenQA/run_uhs_schedules_lvbench.sh                         # everything, all 1549 questions
#        SAMPLE=3 bash VideoJevOpenQA/run_uhs_schedules_lvbench.sh                # quick test (seeded subset)
#        VARIANTS=uhs256 bash VideoJevOpenQA/run_uhs_schedules_lvbench.sh
# Resumes per step if rerun with the same OUT and NPROC. Rough time on 3 A5000s, all questions: grounding uhs512
# ~6-8 h, uhs256 ~3-4 h (level 0 reused); each answering pass ~50 min.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=data/benchmarks/lvbench/questions.jsonl
EXP1=${EXP1:-VideoJevOpenQA/runs/exp1_lvbench_full}   # Dense-N grounding (level 0) and answers come from here
VIDEO_ROOT=${VIDEO_ROOT:-data/benchmarks/lvbench/videos}
SAMPLE=${SAMPLE:-}
SEED=${SEED:-0}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
VARIANTS=${VARIANTS:-"uhs512 uhs256 uhs256_64_32"}
MODEL=${MODEL:-qwen3vl-8b}
OUT=${OUT:-VideoJevOpenQA/runs/uhs_schedules_lvbench_${SAMPLE:+s${SAMPLE}_seed${SEED}}${SAMPLE:-full}}
mkdir -p "$OUT"
SUBSET=()
[ -n "$SAMPLE" ] && SUBSET=(--sample "$SAMPLE" --seed "$SEED")
echo "=== $(date) LVBench ${SAMPLE:-all} questions, variants: $VARIANTS -> $OUT" | tee -a "$OUT/run.log"


for v in $VARIANTS; do
  case $v in  # frames per level
    uhs512) levels=512,256,128 ;; uhs256) levels=256,128,64 ;; uhs256_64_32) levels=256,64,32 ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
  n=${levels%%,*}
  case $n in 512) ctx=98304 ;; 256) ctx=65536 ;; 128) ctx=32768 ;; esac
  dense=$EXP1/dense$n
  [ -s $dense/ground/predictions.jsonl ] || { echo "no $dense/ground/predictions.jsonl"; exit 1; }
  {
    echo "=== $v grounding (level 0 from $dense) $(date)"
    torchrun --standalone --nproc-per-node=$NPROC VideoJevOpenQA/hierarchical_videosiah.py \
      --questions $QUESTIONS "${SUBSET[@]}" --ground-only --level-frames $levels --context $ctx --mass 0.8 \
      --start-from $dense/ground/predictions.jsonl --out $OUT/$v/ground
    echo "=== $v answer: hybrid $(date)"
    torchrun --standalone --nproc-per-node=$NPROC VideoJevOpenQA/answer_from_windows.py \
      --predictions $OUT/$v/ground/predictions.jsonl --model $MODEL --input images --frame-long-edge 640 \
      --window hybrid --video-root $VIDEO_ROOT --out $OUT/$v/hybrid
  } 2>&1 | tee -a "$OUT/run.log"
done

echo "=== done $(date): $OUT/uhs*/hybrid/predictions.jsonl" | tee -a "$OUT/run.log"

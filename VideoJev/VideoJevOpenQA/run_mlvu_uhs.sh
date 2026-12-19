#!/usr/bin/env bash
# UHS on MLVU-Dev (2174 multiple-choice questions, seven tasks), the default UHS setup:
#   System 1  VideoJev-4B zoom 256 -> 64 -> 32 frames (64k context, mass 0.8, max fps 4), --ground-only
#   System 2  Qwen3-VL-8B, hybrid answer (answer_from_windows.py --window hybrid): 32 frames as images at 640 px,
#             8 from each upper level outside the window it chose (global context) + 16 in the final interval
#             (widened to >= 30 s)
# then MLVU's headline metric, M-Avg (mean of the seven per-task accuracies), in $OUT/hybrid/mlvu_summary.json.
#
# Build the questions once:  python3 -I VideoJevOpenQA/prepare_mlvu.py
# Usage: bash VideoJevOpenQA/run_mlvu_uhs.sh                       # all 2174 questions
#        SAMPLE=20 bash VideoJevOpenQA/run_mlvu_uhs.sh             # quick test (seeded subset)
# Resumes per step if rerun with the same OUT and NPROC; use a new OUT when changing settings.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=${QUESTIONS:-data/benchmarks/mlvu/questions.jsonl}
LEVELS=${LEVELS:-256,64,32}
CONTEXT=${CONTEXT:-65536}
MODEL=${MODEL:-qwen3vl-8b}
SAMPLE=${SAMPLE:-}
SEED=${SEED:-0}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
OUT=${OUT:-VideoJevOpenQA/runs/mlvu_uhs_${LEVELS//,/_}${SAMPLE:+_s${SAMPLE}_seed${SEED}}}
[ -s "$QUESTIONS" ] || { echo "no $QUESTIONS: run python3 -I VideoJevOpenQA/prepare_mlvu.py"; exit 1; }
mkdir -p "$OUT"
SUBSET=()
[ -n "$SAMPLE" ] && SUBSET=(--sample "$SAMPLE" --seed "$SEED")

{
  echo "=== $(date) MLVU-Dev ${SAMPLE:-all} questions, UHS $LEVELS (context $CONTEXT) -> $OUT"
  torchrun --standalone --nproc-per-node="$NPROC" VideoJevOpenQA/hierarchical_videosiah.py \
    --questions "$QUESTIONS" "${SUBSET[@]}" --ground-only --level-frames "$LEVELS" --context "$CONTEXT" \
    --mass 0.8 --min-answer-window 30 --out "$OUT/ground"
  echo "=== $(date) answer: hybrid, $MODEL"
  torchrun --standalone --nproc-per-node="$NPROC" VideoJevOpenQA/answer_from_windows.py \
    --predictions "$OUT/ground/predictions.jsonl" --model "$MODEL" --input images --frame-long-edge 640 \
    --window hybrid --out "$OUT/hybrid"
} 2>&1 | tee -a "$OUT/run.log"

python - "$OUT/hybrid/summary.json" <<'EOF' | tee -a "$OUT/run.log"
import json, sys
from pathlib import Path
f = Path(sys.argv[1])
s = json.loads(f.read_text())
tasks = s['per_category']
m_avg = sum(t['accuracy'] for t in tasks.values()) / len(tasks)
out = dict(benchmark='MLVU', split='dev', questions=s['questions'], m_avg=round(m_avg, 4),
           accuracy=s['accuracy'], tasks=len(tasks), per_task=tasks, predictions=s['predictions'])
(f.parent / 'mlvu_summary.json').write_text(json.dumps(out, indent=1))
print(f'\nMLVU-Dev UHS hybrid: M-Avg {100 * m_avg:.1f}  overall {100 * s["accuracy"]:.1f}  '
      f'({s["questions"]} questions, {len(tasks)} tasks)')
for name, t in tasks.items():
    print(f'  {name:<16} {100 * t["accuracy"]:5.1f}  n={t["n"]}')
EOF

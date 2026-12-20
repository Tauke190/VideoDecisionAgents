#!/usr/bin/env bash
# UHS on Video-MME (2700 multiple-choice questions, 900 videos; without subtitles), the default UHS setup:
#   System 1  VideoJev-4B zoom 256 -> 64 -> 32 frames (64k context, mass 0.8, max fps 4), --ground-only
#   System 2  Qwen3-VL-8B, hybrid answer (answer_from_windows.py --window hybrid): 32 frames as images at 640 px,
#             8 from each upper level outside the window it chose (global context) + 16 in the final interval
#             (widened to >= 30 s)
# then Video-MME's overall accuracy, with short / medium / long and per-task accuracies, in $OUT/hybrid/videomme_summary.json.
#
# Build the questions once:  python3 -I VideoJevOpenQA/prepare_videomme.py
# Usage: bash VideoJevOpenQA/run_videomme_uhs.sh                       # all 2700 questions
#        SAMPLE=20 bash VideoJevOpenQA/run_videomme_uhs.sh             # quick test (seeded subset)
# Resumes per step if rerun with the same OUT and NPROC; use a new OUT when changing settings.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=${QUESTIONS:-data/benchmarks/videomme/questions.jsonl}
LEVELS=${LEVELS:-256,64,32}
CONTEXT=${CONTEXT:-65536}
MODEL=${MODEL:-qwen3vl-8b}
SAMPLE=${SAMPLE:-}
SEED=${SEED:-0}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
OUT=${OUT:-VideoJevOpenQA/runs/videomme_uhs_${LEVELS//,/_}${SAMPLE:+_s${SAMPLE}_seed${SEED}}}
[ -s "$QUESTIONS" ] || { echo "no $QUESTIONS: run python3 -I VideoJevOpenQA/prepare_videomme.py"; exit 1; }
mkdir -p "$OUT"
SUBSET=()
[ -n "$SAMPLE" ] && SUBSET=(--sample "$SAMPLE" --seed "$SEED")

{
  echo "=== $(date) Video-MME ${SAMPLE:-all} questions, UHS $LEVELS (context $CONTEXT) -> $OUT"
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
groups = ('short', 'medium', 'long')
durations = {g: s['per_category'][g] for g in groups if g in s['per_category']}
tasks = {k: v for k, v in s['per_category'].items() if k not in groups}
out = dict(benchmark='Video-MME', setting='without_subtitles', questions=s['questions'], accuracy=s['accuracy'],
           per_duration=durations, per_task=tasks, predictions=s['predictions'])
(f.parent / 'videomme_summary.json').write_text(json.dumps(out, indent=1))
print(f'\nVideo-MME UHS hybrid (w/o subs): overall {100 * s["accuracy"]:.1f}  ({s["questions"]} questions)  '
      + '  '.join(f'{g} {100 * t["accuracy"]:.1f}' for g, t in durations.items()))
for name, t in sorted(tasks.items()):
    print(f'  {name:<28} {100 * t["accuracy"]:5.1f}  n={t["n"]}')
EOF

#!/usr/bin/env bash
# Qwen3-VL-8B alone on LVBench with larger uniform frame budgets (no VideoJev): N frames spread evenly over the
# whole video, given as one video with real timestamps at up to 640*640 px per frame. Same answerer, MCQ prompt
# and greedy decoding as exp1's uniform16/32/64 (hierarchical_videosiah.py --fixed-window full), so the numbers
# extend that row of the table.
#
#   uniform128 / uniform256 / uniform512   N frames uniformly over the whole video
#
# Writes $OUT/uniformN/predictions.jsonl and $OUT/summary.md (accuracy, frames on the clue, evidence hit rate).
# Resumes per budget if rerun with the same OUT and NPROC.
#
# Usage: bash VideoJevOpenQA/run_uniform_budget_lvbench.sh
#        BUDGETS="128 256" bash VideoJevOpenQA/run_uniform_budget_lvbench.sh
#        SAMPLE=3 bash VideoJevOpenQA/run_uniform_budget_lvbench.sh          # quick test (seeded subset)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=data/benchmarks/lvbench/questions.jsonl
SAMPLE=${SAMPLE:-}
SEED=${SEED:-0}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
BUDGETS=${BUDGETS:-"128 256 512"}
OUT=${OUT:-VideoJevOpenQA/runs/uniform_budget_lvbench_${SAMPLE:+s${SAMPLE}_seed${SEED}}${SAMPLE:-full}}
mkdir -p "$OUT"
SUBSET=()
[ -n "$SAMPLE" ] && SUBSET=(--sample "$SAMPLE" --seed "$SEED")
echo "=== $(date) LVBench ${SAMPLE:-all} questions, uniform budgets: $BUDGETS -> $OUT" | tee -a "$OUT/run.log"

for n in $BUDGETS; do
  {
    echo "=== uniform$n $(date)"
    torchrun --standalone --nproc-per-node=$NPROC VideoJevOpenQA/hierarchical_videosiah.py \
      --questions $QUESTIONS "${SUBSET[@]}" --fixed-window full --answer-frames $n --out $OUT/uniform$n
  } 2>&1 | tee -a "$OUT/run.log"
done

# Accuracy and evidence hit rate (mean frames inside the clue spans / N, over all questions).
python - "$OUT" $BUDGETS <<'PY' | tee "$OUT/summary.md" | tee -a "$OUT/run.log"
import json, sys
from pathlib import Path
out, budgets = Path(sys.argv[1]), sys.argv[2:]
print('| Method | Budget | Questions | Accuracy % | Frames on the clue | Evidence Hit Rate % | Qwen tokens |')
print('|---|---|---|---|---|---|---|')
for n in budgets:
    f = out / f'uniform{n}' / 'predictions.jsonl'
    if not f.exists():
        print(f'| Qwen3-VL-8B | {n} | missing | | | | |'); continue
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    on = [sum(any(a <= t <= b for a, b in r['spans']) for t in r['system2']['times']) for r in rows]
    frames = sum(len(r['system2']['times']) for r in rows) / len(rows)
    acc = sum(bool(r.get('correct')) for r in rows) / len(rows)
    tokens = sum(r['system2']['input_tokens'] for r in rows) / len(rows)
    print(f'| Qwen3-VL-8B | {n} | {len(rows)} | {100 * acc:.2f} | {sum(on) / len(rows):.2f} '
          f'| {100 * sum(on) / len(rows) / frames:.2f} | {tokens:.0f} |')
PY
echo "=== done $(date): $OUT/summary.md" | tee -a "$OUT/run.log"

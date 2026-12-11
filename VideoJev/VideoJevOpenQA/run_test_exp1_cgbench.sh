#!/usr/bin/env bash
# Experiment 1 -- is hierarchical refinement necessary?
# Same Qwen3.5-4B answerer, MCQ prompt and greedy decoding for every method, on CG-Bench questions from
# N_VIDEOS distinct videos (one question per video, seeded). Every method goes through
# hierarchical_videosiah.py's answer(), so only the choice of frames differs.
#
#   blind            question + options only, no video (answer-prior floor)
#   uniform16/32/64  N frames uniformly over the whole video (no VideoJev)
#   top1             flat VideoJev scan, 128 frames (32k ctx), no refinement
#   dense256         flat VideoJev scan, 256 frames (64k ctx, same per-frame res as top1)
#   dense512         flat VideoJev scan, 512 frames (98k ctx, ~same per-frame res)
#   uhs              UHS: zoom every question 3 levels (128 -> 64 -> 32 frames), single chain
#   oracle32         32 frames inside the ground-truth clue spans (upper bound, not a baseline)
#
# VideoJev methods: each level's region = the smallest stretch holding MASS (0.8) of VideoJev's
# probability; Qwen gets ANSWER_FRAMES (32) frames over the last region widened to >= MIN_ANSWER_WINDOW
# (30 s). So top1 / dense differ from uhs only in not zooming. Uniform-32 and the oracle also get 32.
#
# Usage: bash VideoJevOpenQA/run_exp1_cgbench.sh
#        METHODS="uniform32 uhs" N_VIDEOS=50 bash VideoJevOpenQA/run_exp1_cgbench.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

QUESTIONS=${QUESTIONS:-data/benchmarks/cgbench/questions.jsonl}
N_VIDEOS=${N_VIDEOS:-50}
SEED=${SEED:-0}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
ANSWER_FRAMES=${ANSWER_FRAMES:-32}
MASS=${MASS:-0.8}
MIN_ANSWER_WINDOW=${MIN_ANSWER_WINDOW:-30}
METHODS=${METHODS:-"blind uniform16 uniform32 uniform64 top1 dense256 dense512 uhs oracle32"}
OUT=${OUT:-VideoJevOpenQA/runs/exp1_cgbench_v${N_VIDEOS}_s${SEED}}
mkdir -p "$OUT"

# one question per video, N_VIDEOS videos that exist on disk
if [ ! -s "$OUT/ids.txt" ]; then
python - "$QUESTIONS" "$N_VIDEOS" "$SEED" > "$OUT/ids.txt" <<'EOF'
import json, random, sys
from collections import defaultdict
from pathlib import Path
src, n, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
by_video = defaultdict(list)
for line in src.read_text().splitlines():
    r = json.loads(line)
    if (src.parent / r['video_path']).exists():
        by_video[r['video_path']].append(r['id'])
rng = random.Random(seed)
videos = rng.sample(sorted(by_video), n)
print(','.join(rng.choice(sorted(by_video[v])) for v in sorted(videos)))
EOF
fi
IDS=$(cat "$OUT/ids.txt")
echo "$(tr ',' '\n' < "$OUT/ids.txt" | wc -l) questions -> $OUT"

run() { torchrun --standalone --nproc-per-node=$NPROC VideoJevOpenQA/hierarchical_videosiah.py \
          --questions $QUESTIONS --ids "$IDS" --answer-frames $ANSWER_FRAMES "$@"; }

# VideoJev methods: System 1 alone first (bigger contexts fit without Qwen on the GPU), then Qwen.
grounded() {  # name, then System 1 args
  local name=$1; shift
  run --ground-only --mass $MASS "$@" --out $OUT/$name/ground
  run --reuse $OUT/$name/ground/predictions.jsonl --min-answer-window $MIN_ANSWER_WINDOW --out $OUT/$name
}

for m in $METHODS; do
  echo "=== $m"
  case $m in
    blind)    run --fixed-window blind --out $OUT/$m ;;
    uniform*) run --fixed-window full --answer-frames ${m#uniform} --out $OUT/$m ;;
    oracle*)  run --fixed-window clue --answer-frames ${m#oracle} --out $OUT/$m ;;
    top1)     grounded top1 --frames 128 --context 32768 --max-depth 1 ;;
    dense256) grounded dense256 --frames 256 --context 65536 --max-depth 1 ;;
    dense512) grounded dense512 --frames 512 --context 98304 --max-depth 1 ;;
    uhs)      grounded uhs --frames 128 --context 32768 --max-depth 3 ;;
    *) echo "unknown method $m"; exit 1 ;;
  esac
done

python VideoJevOpenQA/exp1_summary.py $OUT

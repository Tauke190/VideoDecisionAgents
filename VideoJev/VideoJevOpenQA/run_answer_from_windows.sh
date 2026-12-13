#!/usr/bin/env bash
# System 2 comparison: answer a UHS run's questions with other video LLMs, from the windows UHS already chose
# (no VideoJev). One model at a time, every GPU shards the questions; resumes per model.
#
# Usage: bash VideoJevOpenQA/run_answer_from_windows.sh                     # all models, run lvbench_uhs
#        RUN=VideoJevOpenQA/runs/lvbench_uhs MODELS="qwen3vl-8b internvl3-8b" bash VideoJevOpenQA/run_answer_from_windows.sh
#        bash VideoJevOpenQA/run_answer_from_windows.sh --answer-frames 64 # extra args go to answer_from_windows.py
#        INPUT=video bash VideoJevOpenQA/run_answer_from_windows.sh        # frames as one video (old behaviour)
# INPUT=images (default): the Qwen models get the frames as separate images (--input images), every frame at the
# same size, longer side FRAME_LONG_EDGE=640 px as in the paper (--frame-long-edge); LLaVA-OV and InternVL always
# get one video. Results go to $RUN/system2_images, video input to $RUN/system2.
# Use a different OUT when changing extra arguments (resume is by question id only).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
source scripts/env.sh

RUN=${RUN:-VideoJevOpenQA/runs/lvbench_uhs}           # the UHS run whose windows are reused
MODELS=${MODELS:-"qwen3vl-8b qwen25vl-7b qwen2vl-7b llava-ov-7b internvl3-8b"}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
INPUT=${INPUT:-images}
FRAME_LONG_EDGE=${FRAME_LONG_EDGE:-640}
case $INPUT in images) OUT=${OUT:-$RUN/system2_images} ;; video) OUT=${OUT:-$RUN/system2} ;;
  *) echo "INPUT must be images or video"; exit 1 ;; esac
[ -s "$RUN/predictions.jsonl" ] || { echo "no $RUN/predictions.jsonl"; exit 1; }
mkdir -p "$OUT"

for m in $MODELS; do
  input=$INPUT; size=()
  case $m in llava-ov*|internvl*) input=video ;; esac  # --input images is Qwen-only
  [ "$input" = images ] && size=(--frame-long-edge "$FRAME_LONG_EDGE")
  echo "=== $m ($input) -> $OUT/$m"
  torchrun --standalone --nproc-per-node="$NPROC" VideoJevOpenQA/answer_from_windows.py \
    --predictions "$RUN/predictions.jsonl" --model "$m" --input "$input" "${size[@]}" --out "$OUT/$m" "$@" 2>&1 | tee -a "$OUT/$m.log"
done

python - "$OUT" $MODELS <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
print(f'\n{"model":<14} {"input":<6} {"acc %":>6} {"UHS run %":>9} {"n":>5} {"unparsed":>8} {"tokens":>7} {"s/q":>5}')
for m in sys.argv[2:]:
    f = out / m / 'summary.json'
    if f.exists():
        s = json.loads(f.read_text())
        print(f'{m:<14} {s.get("input", "video"):<6} {100 * s["accuracy"]:>6.1f} {100 * s["uhs_run_accuracy"]:>9.1f} {s["questions"]:>5} '
              f'{s["unparsed"]:>8} {s["mean_input_tokens"]:>7} {sum(s["mean_seconds"].values()):>5.1f}')
EOF

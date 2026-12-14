#!/usr/bin/env bash
# System 2 comparison: answer a UHS run's questions with other video LLMs, from the windows UHS already chose
# (no VideoJev). One model at a time, every GPU shards the questions; resumes per model.
#
# Usage: bash VideoJevOpenQA/run_answer_from_windows.sh                     # all models, run lvbench_uhs
#        RUN=VideoJevOpenQA/runs/lvbench_uhs MODELS="qwen3vl-8b internvl3-8b" bash VideoJevOpenQA/run_answer_from_windows.sh
#        bash VideoJevOpenQA/run_answer_from_windows.sh --answer-frames 64 # extra args go to answer_from_windows.py
#        INPUT=video bash VideoJevOpenQA/run_answer_from_windows.sh        # frames as one video (old behaviour)
#        WINDOW=final MODELS=qwen3vl-8b bash VideoJevOpenQA/run_answer_from_windows.sh
#                                   # 32 frames over UHS's last window as is (no 30 s widening) -> ${OUT}_final
#        WINDOW=answer MODELS=qwen3vl-8b bash VideoJevOpenQA/run_answer_from_windows.sh
#                                   # no hybrid: 32 frames over the answer window -> $OUT without suffix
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
VIDEO_ROOT=${VIDEO_ROOT:-data/benchmarks/lvbench/videos}  # used only for saved video paths missing on this machine
WINDOW=${WINDOW:-hybrid}  # hybrid: 8 frames per upper UHS level outside its window + 16 in the final interval;
                          # answer: 32 over the run's answer_windows; final: 32 over UHS's last window, not widened
case $WINDOW in hybrid) suffix=_hybrid ;; answer) suffix= ;; final) suffix=_final ;;
  *) echo "WINDOW must be answer, final or hybrid"; exit 1 ;; esac
case $INPUT in images) OUT=${OUT:-$RUN/system2_images$suffix} ;; video) OUT=${OUT:-$RUN/system2$suffix} ;;
  *) echo "INPUT must be images or video"; exit 1 ;; esac
[ -s "$RUN/predictions.jsonl" ] || { echo "no $RUN/predictions.jsonl"; exit 1; }
mkdir -p "$OUT"

for m in $MODELS; do
  input=$INPUT; size=()
  case $m in llava-ov*|internvl*) input=video ;; esac  # --input images is Qwen-only
  [ "$input" = images ] && size=(--frame-long-edge "$FRAME_LONG_EDGE")
  echo "=== $m ($input, window=$WINDOW) -> $OUT/$m"
  torchrun --standalone --nproc-per-node="$NPROC" VideoJevOpenQA/answer_from_windows.py \
    --predictions "$RUN/predictions.jsonl" --model "$m" --input "$input" --window "$WINDOW" --video-root "$VIDEO_ROOT" "${size[@]}" --out "$OUT/$m" "$@" 2>&1 | tee -a "$OUT/$m.log"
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

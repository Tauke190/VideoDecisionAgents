#!/usr/bin/env bash
# Frames System I explores on LVBench (scripts/system1_frames.py), from a finished run -> printed and saved to
# runs/<run>_system1_frames.txt.
#   bash scripts/system1_frames.sh [run dir] [extra args for system1_frames.py, e.g. --manifest <jsonl>]
#     [run dir]  default runs/loopseek_bench5 (bash run.sh bench5: its LVBench questions); if that run does not exist,
#                runs/lvbench_sample50 (50 questions, the table then also estimates all 1,549)
# Only the Python standard library is needed: no conda env, no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}

if [ $# -ge 1 ] && [ "${1#-}" = "$1" ]; then RUN=${1%/}; shift
elif [ -s runs/loopseek_bench5/results.jsonl ]; then RUN=runs/loopseek_bench5
else RUN=runs/lvbench_sample50; echo "runs/loopseek_bench5 not found: using $RUN" >&2; fi

[ -s "$RUN/results.jsonl" ] || { echo "$RUN/results.jsonl missing: run the search first (bash run.sh bench5)" >&2; exit 2; }

OUT=runs/$(basename "$RUN")_system1_frames.txt
"$PY" scripts/system1_frames.py "$RUN" "$@" | tee "$OUT"
echo "saved to $OUT" >&2

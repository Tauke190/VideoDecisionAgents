#!/usr/bin/env bash
# LoopSeek on all of LVBench (1,549 questions, data/manifests/lvbench/lvbench.jsonl): System I searches every question,
# System II answers -> runs/$NAME (results.jsonl, trajectories.jsonl, summary.json), log logs/$NAME.log. At the end, the
# frames System I explored (scripts/system1_frames.sh) -> runs/${NAME}_system1_frames.txt.
#   bash scripts/run_lvbench.sh            go on where the last run stopped (finished questions are skipped)
#   RESTART=1 bash scripts/run_lvbench.sh  delete runs/$NAME and start over
# SMALL_GPUS=1 (24 GB GPUs): System II (vLLM) with max_model_len 16384 and gpu_memory_utilization 0.9; the repository's
# settings (32768, 0.85) do not fit its KV cache there. Default: the repository's settings. For a Slurm cluster:
# scripts/run_lvbench.slurm.
# Settings (environment): GPUS (default "0,1": System I on the first GPU, System II on the second), BATCH (questions in
# flight, default 2; 1 if it runs out of GPU memory), NAME (default lvbench_full).
# Runs in the foreground with a progress bar (finished questions, ETA, accuracy so far); Ctrl-C stops the run. Start it
# inside tmux / screen to leave it running after you log out.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0,2}
BATCH=${BATCH:-2}
NAME=${NAME:-lvbench_full}
RESTART=${RESTART:-0}
SMALL=()
[ "${SMALL_GPUS:-0}" = 1 ] && SMALL=(reader.vllm.max_model_len=16384 reader.vllm.gpu_memory_utilization=0.9)
PY=$PWD/.venv/bin/python
VLLM_PY=$PWD/.venv-vllm/bin/python

[ -s data/manifests/lvbench/lvbench.jsonl ] || { echo "data/manifests/lvbench/lvbench.jsonl missing: build it with
  .venv/bin/python scripts/prepare_eval_benches.py lvbench --root ~/datasets/LVBench --out data/manifests/lvbench --build-only" >&2; exit 2; }
[ -s data/policy_set.json ] || { echo "data/policy_set.json missing (bash run.sh weights)" >&2; exit 2; }
[ -x "$PY" ] && [ -x "$VLLM_PY" ] || { echo ".venv or .venv-vllm missing (bash run.sh setup)" >&2; exit 2; }
if pgrep -f "run_agent_v3.py --name $NAME( |$)" >/dev/null; then
  echo "a run named $NAME is already going (pgrep -af run_agent_v3): stop it first" >&2; exit 2
fi

CFG="configs/default.yaml configs/loopseek.yaml"
[[ $GPUS == *,* ]] && CFG="$CFG configs/two_gpu.yaml"

if [ "$RESTART" = 1 ] && [ -e "runs/$NAME" ]; then
  echo "RESTART=1: deleting runs/$NAME"
  rm -rf "runs/$NAME" "runs/${NAME}_system1_frames.txt"
fi
mkdir -p runs logs
done_n=0; [ -f "runs/$NAME/results.jsonl" ] && done_n=$(wc -l < "runs/$NAME/results.jsonl")
echo "== $(date '+%F %T') $NAME: GPUs $GPUS, $BATCH questions at a time, $done_n of 1549 already done; log logs/$NAME.log"

export CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PATH=$PATH:$(dirname "$VLLM_PY")
"$PY" scripts/run_agent_v3.py --name "$NAME" --config $CFG \
  --manifest lvbench --file lvbench.jsonl --checkpoint data/policy_set.json \
  --controller nanojev --localizer nanojev --selector nanojev --verifier nanojev --mode greedy \
  --batch-questions "$BATCH" --set reader.vllm.python="$VLLM_PY" project.wandb_mode=disabled \
  "${SMALL[@]}" \
  >> "logs/$NAME.log" 2>&1 &
pid=$!
trap 'echo; echo "stopping the run (pid $pid); run this script again to resume" >&2; kill -TERM $pid 2>/dev/null; wait $pid; exit 130' INT TERM

# progress bar: questions in runs/$NAME/results.jsonl (one line per finished question), redrawn every 5 s
TOTAL=1549 start=$(date +%s)
hms() { printf '%d:%02d:%02d' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
bar() {
  local n w=40 el=$(( $(date +%s) - start )) new eta="--:--:--" acc="" ok
  n=0; [ -f "runs/$NAME/results.jsonl" ] && n=$(wc -l < "runs/$NAME/results.jsonl")
  new=$((n - done_n))
  [ "$new" -gt 0 ] && eta=$(hms $(( el * (TOTAL - n) / new )))
  if [ "$n" -gt 0 ]; then
    ok=$(grep -c '"correct": true' "runs/$NAME/results.jsonl" || true)
    acc=$(awk -v a="$ok" -v b="$n" 'BEGIN{printf "  acc %.1f%%", 100*a/b}')
  fi
  local fill=$(( n * w / TOTAL ))
  printf '\r[%s%s] %4d/%d %3d%%  elapsed %s  ETA %s%s ' \
    "$(printf '%*s' $fill '' | tr ' ' '#')" "$(printf '%*s' $((w - fill)) '' | tr ' ' '.')" \
    "$n" "$TOTAL" $(( n * 100 / TOTAL )) "$(hms $el)" "$eta" "$acc"
}
while kill -0 $pid 2>/dev/null; do bar; sleep 5; done
bar; echo
wait $pid || { echo "the run failed: tail logs/$NAME.log; run this script again to resume" >&2; exit 1; }
trap - INT TERM

echo "== $(date '+%F %T') search done: runs/$NAME"
bash scripts/system1_frames.sh "runs/$NAME"

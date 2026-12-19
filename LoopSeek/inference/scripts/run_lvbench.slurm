#!/usr/bin/env bash
#SBATCH --job-name=loopseek_lvbench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# LoopSeek on all of LVBench (1,549 questions, data/manifests/lvbench/lvbench.jsonl) on one node with 4 GPUs of 48 GB,
# with the repository's settings (configs/default.yaml + loopseek.yaml + two_gpu.yaml, 8 questions in flight): two
# processes, each on a pair of GPUs (System I on the first, System II on the second), sharing one question queue.
# Shards runs/${NAME}_p0, _p1 are merged into runs/$NAME, then the frames System I explored -> runs/${NAME}_system1_frames.txt.
#   cd inference && mkdir -p logs && sbatch scripts/run_lvbench.slurm             go on where the last job stopped
#   cd inference && RESTART=1 sbatch scripts/run_lvbench.slurm                    delete the old run and start over
# Submit from inference/ (the job runs in the submit directory). Add your cluster's partition / account with
# sbatch -p <partition> -A <account>, or #SBATCH lines above. Job log: logs/loopseek_lvbench_<jobid>.out (progress
# every minute); per process logs/${NAME}_p<i>.log.
# Settings (environment, passed through by sbatch): NAME (default lvbench_full), BATCH (questions in flight per process,
# default 8), PY / VLLM_PY (Python of System I / of System II's vLLM, default .venv / .venv-vllm of inference/).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/run_agent_v3.py ] || { echo "submit from inference/ (cd inference && sbatch scripts/run_lvbench.slurm)" >&2; exit 2; }
NAME=${NAME:-lvbench_full}
BATCH=${BATCH:-8}
RESTART=${RESTART:-0}
PY=${PY:-$PWD/.venv/bin/python}
VLLM_PY=${VLLM_PY:-$PWD/.venv-vllm/bin/python}
TOTAL=1549

[ -s data/manifests/lvbench/lvbench.jsonl ] || { echo "data/manifests/lvbench/lvbench.jsonl missing: build it with
  $PY scripts/prepare_eval_benches.py lvbench --root <LVBench dir> --out data/manifests/lvbench --build-only" >&2; exit 2; }
[ -s data/policy_set.json ] || { echo "data/policy_set.json missing (bash run.sh weights)" >&2; exit 2; }
[ -x "$PY" ] && [ -x "$VLLM_PY" ] || { echo "$PY or $VLLM_PY missing (bash run.sh setup)" >&2; exit 2; }

# GPU pairs from the GPUs Slurm gave this job (CUDA_VISIBLE_DEVICES holds their ids): "a,b c,d"
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ $(( ${#gpus[@]} % 2 )) -eq 0 ] && [ ${#gpus[@]} -ge 2 ] || { echo "need an even number of GPUs, got ${gpus[*]}" >&2; exit 2; }
groups=()
for ((k = 0; k < ${#gpus[@]}; k += 2)); do groups+=("${gpus[k]},${gpus[k+1]}"); done
n=${#groups[@]}

if [ "$RESTART" = 1 ]; then
  echo "RESTART=1: deleting runs/$NAME runs/${NAME}_p*"
  rm -rf "runs/$NAME" runs/"${NAME}"_p* "runs/${NAME}_system1_frames.txt"
fi
mkdir -p runs logs
queue=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/loopseek_queue.XXXXXX")
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH=$PATH:$(dirname "$VLLM_PY")

count() {   # finished questions over all shards (a question is in one shard's results.jsonl)
  { cat runs/"${NAME}"_p*/results.jsonl 2>/dev/null || true; } | wc -l
}
ncorrect() { { cat runs/"${NAME}"_p*/results.jsonl 2>/dev/null || true; } | grep -c '"correct": true' || true; }
shard() {   # shard <i>: one process on GPU pair i
  local i=$1
  CUDA_VISIBLE_DEVICES=${groups[$i]} "$PY" scripts/run_agent_v3.py --name "${NAME}_p$i" --shard "$i/$n" --queue "$queue" \
    --config configs/default.yaml configs/loopseek.yaml configs/two_gpu.yaml \
    --manifest lvbench --file lvbench.jsonl --checkpoint data/policy_set.json \
    --controller nanojev --localizer nanojev --selector nanojev --verifier nanojev --mode greedy \
    --batch-questions "$BATCH" --set reader.vllm.python="$VLLM_PY" project.wandb_mode=disabled \
    >> "logs/${NAME}_p$i.log" 2>&1
}
hms() { printf '%d:%02d:%02d' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
progress() {   # one line per call (a log file, not a terminal): bar, count, elapsed, ETA, accuracy so far
  local d el new eta="--:--:--" acc="" fill w=40
  d=$(count); el=$(( $(date +%s) - start )); new=$((d - done0))
  [ "$new" -gt 0 ] && eta=$(hms $(( el * (TOTAL - d) / new )))
  [ "$d" -gt 0 ] && acc=$(awk -v a="$(ncorrect)" -v b="$d" 'BEGIN{printf "  acc %.1f%%", 100*a/b}')
  fill=$(( d * w / TOTAL ))
  printf '%s [%s%s] %4d/%d %3d%%  elapsed %s  ETA %s%s\n' "$(date '+%F %T')" \
    "$(printf '%*s' $fill '' | tr ' ' '#')" "$(printf '%*s' $((w - fill)) '' | tr ' ' '.')" \
    "$d" "$TOTAL" $(( d * 100 / TOTAL )) "$(hms $el)" "$eta" "$acc"
}

done0=$(count) start=$(date +%s)
echo "== $(date '+%F %T') job ${SLURM_JOB_ID:-local} on $(hostname): $n processes on GPU pairs ${groups[*]}," \
     "$BATCH questions in flight each, $done0 of $TOTAL already done"
pids=()
for i in $(seq 0 $((n - 1))); do shard "$i" & pids+=($!); done
trap 'echo "stopping (job ended or cancelled); sbatch again to resume" >&2; kill -TERM "${pids[@]}" 2>/dev/null; wait; exit 130' INT TERM

while true; do
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  progress; sleep 60
done
failed=()
for i in "${!pids[@]}"; do wait "${pids[$i]}" || failed+=("$i"); done
if [ ${#failed[@]} -gt 0 ]; then   # a failed process runs once more: it resumes and retries its failed questions
  pids=()
  for i in "${failed[@]}"; do echo "process $i failed, retrying once (logs/${NAME}_p$i.log)" >&2; shard "$i" & pids+=($!); done
  while true; do
    alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ $alive = 1 ] || break
    progress; sleep 60
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "a process failed twice: tail logs/${NAME}_p*.log" >&2; exit 1; }; done
fi
progress
trap - INT TERM
rm -rf "$queue"

shards=(); for i in $(seq 0 $((n - 1))); do shards+=("runs/${NAME}_p$i"); done
"$PY" scripts/merge_shards.py --out "runs/$NAME" "${shards[@]}"
cp "runs/${NAME}_p0/config.yaml" "runs/$NAME/config.yaml" 2>/dev/null || true
echo "== $(date '+%F %T') search done: runs/$NAME ($(wc -l < "runs/$NAME/results.jsonl") questions)"
OUT=runs/${NAME}_system1_frames.txt
"$PY" scripts/system1_frames.py "runs/$NAME" --manifest data/manifests/lvbench/lvbench.jsonl | tee "$OUT"

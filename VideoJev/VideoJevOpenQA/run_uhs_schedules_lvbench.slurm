#!/bin/bash
#SBATCH --job-name=uhs_schedules_lvbench
#SBATCH --output=/home/av354855/projects/VideoDecisionAgents/VideoJev/slurmlogs/uhs_schedules_lvbench-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem48
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=6
#SBATCH --mem=128G
# Denser UHS trees on all 1549 LVBench questions (see run_uhs_schedules_lvbench.sh), 4 x 48GB GPUs:
#   uhs512  512 -> 256 -> 128 frames,  uhs256  256 -> 128 -> 64 frames,  uhs256_64_32  256 -> 64 -> 32 frames
# Answered with the hybrid (global context from the upper levels + the final interval).
# Level 0 comes from exp1's Dense-512 / Dense-256 grounding, which must be on this node under EXP1.
# Resubmitting resumes every unfinished step, as long as OUT and the GPU count stay the same.
#
# Usage: sbatch VideoJevOpenQA/run_uhs_schedules_lvbench.slurm
#        VARIANTS=uhs256_64_32 sbatch VideoJevOpenQA/run_uhs_schedules_lvbench.slurm
#        SAMPLE=3 sbatch VideoJevOpenQA/run_uhs_schedules_lvbench.slurm      # smoke test
# sbatch passes the environment through, so VARIANTS, SAMPLE, SEED, OUT, EXP1 and VIDEO_ROOT reach
# run_uhs_schedules_lvbench.sh.

module load anaconda3
module load cuda
set -euo pipefail

ROOT=${ROOT:-/home/av354855/projects/VideoDecisionAgents/VideoJev}
cd "$ROOT"
QUESTIONS=$ROOT/data/benchmarks/lvbench/questions.jsonl  # fixed in run_uhs_schedules_lvbench.sh
export EXP1=${EXP1:-VideoJevOpenQA/runs/exp1_lvbench_full}
export NPROC=${SLURM_GPUS_ON_NODE:-4}
export TQDM_MININTERVAL=60

echo "Job started at $(date) on $(hostname), $NPROC GPUs"
nvidia-smi

# Fail now, not hours in, if any video or the Dense-N level 0 is missing on this node.
for v in ${VARIANTS:-uhs512 uhs256 uhs256_64_32}; do
  n=${v#uhs}; f=$EXP1/dense${n%%_*}/ground/predictions.jsonl
  [ -s "$f" ] || { echo "missing $f (level 0 for $v)"; exit 1; }
  echo "level 0 for $v: $f ($(wc -l < "$f") questions)"
done
.venv/bin/python - "$QUESTIONS" <<'PY'
import json, sys
from pathlib import Path
src = Path(sys.argv[1])
videos = {json.loads(l)['video_path'] for l in src.read_text().splitlines()}
missing = sorted(v for v in videos if not (src.parent / v).exists())
print(f'{len(videos) - len(missing)}/{len(videos)} videos found next to {src}')
if missing:
    sys.exit('missing videos, e.g. ' + ', '.join(missing[:5]))
PY

bash VideoJevOpenQA/run_uhs_schedules_lvbench.sh

echo "Job finished at $(date)"

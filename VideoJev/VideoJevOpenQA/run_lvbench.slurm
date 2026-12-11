#!/bin/bash
#SBATCH --job-name=lvbench_uhs
#SBATCH --output=/home/av354855/projects/VideoDecisionAgents/VideoJev/slurmlogs/lvbench_uhs-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem48
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --qos=group2-2
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# UHS on all 1549 LVBench questions, 4 x 48GB GPUs (one process per GPU).
# Resubmitting resumes, as long as OUT and the GPU count stay the same.
#
# Usage: sbatch VideoJevOpenQA/run_lvbench.slurm
#        OUT=VideoJevOpenQA/runs/lvbench_s20 sbatch VideoJevOpenQA/run_lvbench.slurm --sample 20   # smoke test
# Extra arguments go straight to hierarchical_videosiah.py. QUESTIONS=/path/questions.jsonl overrides the data
# (video paths are relative to that file).

module load anaconda3
module load cuda
set -euo pipefail

ROOT=${ROOT:-/home/av354855/projects/VideoDecisionAgents/VideoJev}
cd "$ROOT"
QUESTIONS=${QUESTIONS:-$ROOT/data/benchmarks/lvbench/questions.jsonl}
export NPROC=${SLURM_GPUS_ON_NODE:-4}
export OUT=${OUT:-VideoJevOpenQA/runs/lvbench_uhs}
export TQDM_MININTERVAL=60

echo "Job started at $(date) on $(hostname), $NPROC GPUs"
nvidia-smi

# Fail now, not hours in, if any video is missing on this node.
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

bash VideoJevOpenQA/run_lvbench.sh --questions "$QUESTIONS" "$@"

echo "summary: $ROOT/$OUT/summary.json"
echo "Job finished at $(date)"

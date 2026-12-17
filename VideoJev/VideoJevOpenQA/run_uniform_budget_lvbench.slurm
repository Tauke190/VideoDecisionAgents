#!/bin/bash
#SBATCH --job-name=uniform_budget_lvbench
#SBATCH --output=/home/av354855/projects/VideoDecisionAgents/VideoJev/slurmlogs/uniform_budget_lvbench-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem48
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=6
#SBATCH --mem=128G
# Qwen3-VL-8B alone with 128 / 256 / 512 uniform frames on all 1549 LVBench questions
# (see run_uniform_budget_lvbench.sh), 4 x 48GB GPUs. 512 frames is ~60k Qwen tokens per question; if it runs
# out of memory, resubmit with BUDGETS=512 and an 80 GB card: sbatch -C gmem80 ...
# Resubmitting resumes every unfinished budget, as long as OUT and the GPU count stay the same.
#
# Usage: sbatch VideoJevOpenQA/run_uniform_budget_lvbench.slurm
#        BUDGETS="128 256" sbatch VideoJevOpenQA/run_uniform_budget_lvbench.slurm
#        SAMPLE=3 sbatch VideoJevOpenQA/run_uniform_budget_lvbench.slurm      # smoke test
# sbatch passes the environment through, so BUDGETS, SAMPLE, SEED and OUT reach run_uniform_budget_lvbench.sh.

module load anaconda3
module load cuda
set -euo pipefail

ROOT=${ROOT:-/home/av354855/projects/VideoDecisionAgents/VideoJev}
cd "$ROOT"
QUESTIONS=$ROOT/data/benchmarks/lvbench/questions.jsonl  # fixed in run_uniform_budget_lvbench.sh
export NPROC=${SLURM_GPUS_ON_NODE:-4}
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

bash VideoJevOpenQA/run_uniform_budget_lvbench.sh

echo "Job finished at $(date)"

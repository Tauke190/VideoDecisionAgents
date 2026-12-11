#!/bin/bash
#SBATCH --job-name=exp1_lvbench
#SBATCH --output=/home/av354855/projects/VideoDecisionAgents/VideoJev/slurmlogs/exp1_lvbench-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem48
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=6
#SBATCH --mem=128G
# Experiment 1 on all 1549 LVBench questions (see run_exp1_lvbench.sh for the methods), 4 x 48GB GPUs.
# ~29 h on 3 A5000s, so roughly 22 h here. Resubmitting resumes every unfinished method, as long as OUT
# and the GPU count stay the same.
#
# Usage: sbatch VideoJevOpenQA/run_exp1_lvbench.slurm
#        METHODS="uniform32 uhs" sbatch VideoJevOpenQA/run_exp1_lvbench.slurm
#        SAMPLE=3 sbatch VideoJevOpenQA/run_exp1_lvbench.slurm      # smoke test
# sbatch passes the environment through, so METHODS, SAMPLE, SEED, OUT, ANSWER_FRAMES, MASS and
# MIN_ANSWER_WINDOW reach run_exp1_lvbench.sh.

module load anaconda3
module load cuda
set -euo pipefail

ROOT=${ROOT:-/home/av354855/projects/VideoDecisionAgents/VideoJev}
cd "$ROOT"
QUESTIONS=$ROOT/data/benchmarks/lvbench/questions.jsonl  # fixed in run_exp1_lvbench.sh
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

bash VideoJevOpenQA/run_exp1_lvbench.sh

echo "Job finished at $(date)"

#!/bin/bash
#SBATCH --job-name=videomme_uhs
#SBATCH --output=/home/av354855/projects/VideoDecisionAgents/VideoJev/slurmlogs/videomme_uhs-%j.out
#SBATCH --gres-flags=enforce-binding
#SBATCH -p gpu
#SBATCH -C gmem48
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=6
#SBATCH --mem=128G
# UHS (256 -> 64 -> 32, hybrid answer) on all 2700 Video-MME questions, 4 x 48GB GPUs (see run_videomme_uhs.sh).
# Resubmitting resumes, as long as OUT and the GPU count stay the same.
#
# Usage: sbatch VideoJevOpenQA/run_videomme_uhs.slurm
#        SAMPLE=20 sbatch VideoJevOpenQA/run_videomme_uhs.slurm      # smoke test
# sbatch passes the environment through, so SAMPLE, SEED, OUT, LEVELS, CONTEXT, MODEL and QUESTIONS reach
# run_videomme_uhs.sh. Video paths are relative to QUESTIONS (data/benchmarks/videomme/videos/*.mp4 -> the files prepare_videomme.py found).

module load anaconda3
module load cuda
set -euo pipefail

ROOT=${ROOT:-/home/av354855/projects/VideoDecisionAgents/VideoJev}
cd "$ROOT"
export QUESTIONS=${QUESTIONS:-$ROOT/data/benchmarks/videomme/questions.jsonl}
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

bash VideoJevOpenQA/run_videomme_uhs.sh

echo "Job finished at $(date)"

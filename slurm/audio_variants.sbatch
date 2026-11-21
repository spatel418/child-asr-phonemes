#!/bin/bash
# Simple audio filter variants of val (no training). Array: 4 variants x 4 shards = 16 tasks.
#   sbatch slurm/audio_variants.sbatch <items.jsonl> <out-root>
#SBATCH --job-name=audvar
#SBATCH --account=p32576
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-15
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd /projects/p32576/simron/repos/pasketti-rlvr
V=(hp gate sub25 sub50)
/projects/p32576/simron/envs/pasketti-phonetic/bin/python -I scripts/audio_variants.py --items "$1" --out-root "$2" \
    --variant ${V[$((SLURM_ARRAY_TASK_ID / 4))]} --shard $((SLURM_ARRAY_TASK_ID % 4)) --nshards 4

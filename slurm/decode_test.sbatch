#!/bin/bash
# Test-set decode (run once; research log 2026-11-21 test plan).  sbatch slurm/decode_test.sbatch --sft RUNS/x [--rl RUNS/y | --pasketti] --out RUNS/z
#SBATCH --job-name=dectest
#SBATCH --account=p32992
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd /projects/p32576/simron/repos/pasketti-rlvr
export HF_HOME=/projects/p32576/simron/hf_cache HF_HUB_OFFLINE=1
unset TRANSFORMERS_CACHE
/projects/p32576/simron/envs/pasketti-phonetic/bin/python -I scripts/decode_test.py "$@"

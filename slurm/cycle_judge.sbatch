#!/bin/bash
# Cycle-consistency judge: train the text-to-encoder model, then run the judge check (no RL).
#   sbatch slurm/cycle_judge.sbatch <out dir> --init RUNS/sft-... [train options]   (check uses the same out dir)
#SBATCH --job-name=cycle
#SBATCH --account=p32992
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd /projects/p32576/simron/repos/pasketti-rlvr
export HF_HOME=/projects/p32576/simron/hf_cache HF_HUB_OFFLINE=1
unset TRANSFORMERS_CACHE
PY=/projects/p32576/simron/envs/pasketti-phonetic/bin/python
OUT=$1; shift
INIT=$1; shift; INIT=$1; shift      # expects: --init <dir>
CLIPS=${CHECK_CLIPS:-3000}
echo "job $SLURM_JOB_ID host $(hostname) commit $(cat .git/$(cut -d" " -f2 .git/HEAD) | cut -c1-7) out $OUT init $INIT"
$PY -I scripts/cycle_judge.py train --init "$INIT" --out "$OUT" "$@"
$PY -I scripts/cycle_judge.py check --init "$INIT" --out "$OUT" --clips "$CLIPS"

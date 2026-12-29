#!/bin/bash
#SBATCH --job-name=semanticflow_eval
#SBATCH --gpus=1
#SBATCH --time=01:00:00

# Submit from the repository root with the seflow environment active.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${SENSOR:?Set SENSOR to the processed sensor directory.}"
: "${CHECKPOINT:?Set CHECKPOINT to a trained Lightning checkpoint.}"

python eval.py wandb_mode=offline dataset_path="$SENSOR" \
    checkpoint="$CHECKPOINT" av2_mode=val "$@"

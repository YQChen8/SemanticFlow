#!/bin/bash
#SBATCH --job-name=semanticflow
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=3-00:00:00

# Submit from the repository root with the seflow environment active.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${SENSOR:?Set SENSOR to the processed directory containing train and val.}"

python train.py slurm_id="${SLURM_JOB_ID:-0}" wandb_mode=offline \
    train_data="$SENSOR/train" val_data="$SENSOR/val" \
    num_workers="${SLURM_CPUS_PER_TASK:-8}" model=deflow model.target.num_iters=2 \
    lr=2e-4 epochs=1000 batch_size=2 model.val_monitor=val/Dynamic/Mean loss_fn=seflowLoss \
    'add_seloss={chamfer_dis:1.0,static_flow_loss:1.0,dynamic_chamfer_dis:1.0,cluster_based_pc0pc1:1.0,rigid_loss:1.0,smooth_loss:0.5,mask_loss:0.0,bf_mask_loss:0.1,fg_consistent:5.0}' \
    "$@"

#!/bin/bash
#SBATCH --job-name=semanticflow_prepare
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00

# Submit from the repository root with the dataprocess environment active.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${AV2:?Set AV2 to the parent of sensor and 3d_scene_flow.}"
if (( $# == 0 )); then
    set -- train val test
fi
for split in "$@"; do
    case "$split" in
        train|val|test) ;;
        *) echo "Expected train, val or test." >&2; exit 2 ;;
    esac
    python dataprocess/extract_av2.py --av2_type sensor --data_mode "$split" \
        --argo_dir "$AV2" --output_dir "$AV2/preprocess" \
        --mask_dir "$AV2/3d_scene_flow" --nproc "${SLURM_CPUS_PER_TASK:-4}"
done

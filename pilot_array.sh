#!/bin/bash
#SBATCH --job-name=market_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pilot_%A_%a.out
#SBATCH --error=logs/pilot_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

CONFIG="${CONFIG:-config.yaml}"

OFFSET="${OFFSET:-0}"

COMBINATION_ID=$((OFFSET + SLURM_ARRAY_TASK_ID))

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Job ID: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Offset: ${OFFSET}"
echo "Combination ID: ${COMBINATION_ID}"
echo "Config: ${CONFIG}"

python -u scripts/pilot.py \
    --config "${CONFIG}" \
    --stage simulate \
    --combination-id "${COMBINATION_ID}"

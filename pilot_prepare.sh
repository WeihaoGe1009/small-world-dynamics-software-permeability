#!/bin/bash
#SBATCH --job-name=market_prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare_%j.out
#SBATCH --error=logs/prepare_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

CONFIG="${CONFIG:-config.yaml}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u scripts/pilot.py \
    --config "${CONFIG}" \
    --stage prepare

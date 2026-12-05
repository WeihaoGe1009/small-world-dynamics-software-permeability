#!/bin/bash

set -euo pipefail

CONFIG="${1:-config.yaml}"

MAX_ARRAY_SIZE="${MAX_ARRAY_SIZE:-1000}"
MAX_CONCURRENT="${MAX_CONCURRENT:-100}"

mkdir -p logs

CONFIG=$(realpath "${CONFIG}")

# Obtain the output directory from the config.
OUTPUT_DIR=$(python - "${CONFIG}" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as f:
    config = yaml.safe_load(f)

print(config["project"]["output_dir"])
PY
)

GRID="${OUTPUT_DIR}/pilot/grids/simulation_grid.csv"

if [[ ! -f "${GRID}" ]]; then
    echo "Simulation grid does not exist: ${GRID}"
    exit 1
fi

# Count actual cases, excluding the CSV header.
N_CASES=$(python - "${GRID}" <<'PY'
import sys
import csv

with open(sys.argv[1], newline="") as f:
    reader = csv.DictReader(f)
    print(sum(1 for _ in reader))
PY
)

if (( N_CASES <= 0 )); then
    echo "No simulation cases found."
    exit 1
fi

echo "Config: ${CONFIG}"
echo "Simulation grid: ${GRID}"
echo "Total cases: ${N_CASES}"
echo "Maximum array size: ${MAX_ARRAY_SIZE}"

SUBMISSION_LOG="${OUTPUT_DIR}/pilot/submitted_jobs.tsv"

printf "job_id\toffset\tfirst_case\tlast_case\n" \
    > "${SUBMISSION_LOG}"

for ((OFFSET=0; OFFSET<N_CASES; OFFSET+=MAX_ARRAY_SIZE)); do

    REMAINING=$((N_CASES - OFFSET))

    if (( REMAINING < MAX_ARRAY_SIZE )); then
        ARRAY_SIZE=${REMAINING}
    else
        ARRAY_SIZE=${MAX_ARRAY_SIZE}
    fi

    ARRAY_END=$((ARRAY_SIZE - 1))
    LAST_CASE=$((OFFSET + ARRAY_END))

    JOB_ID=$(sbatch \
        --parsable \
        --array="0-${ARRAY_END}%${MAX_CONCURRENT}" \
        --export="ALL,OFFSET=${OFFSET},CONFIG=${CONFIG}" \
        pilot_array.sh)

    printf "%s\t%d\t%d\t%d\n" \
        "${JOB_ID}" \
        "${OFFSET}" \
        "${OFFSET}" \
        "${LAST_CASE}" \
        >> "${SUBMISSION_LOG}"

    echo "Submitted ${JOB_ID}: cases ${OFFSET}-${LAST_CASE}"

done

echo "Submission log: ${SUBMISSION_LOG}"

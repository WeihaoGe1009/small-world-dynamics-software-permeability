# Running the Simulations

## Software Market Localization in Small-World Networks

The computational workflow consists of pilot experiments, pilot analysis, and production simulations. Production simulations support batched execution on HPC systems using Slurm.

All commands below are intended to be executed from the project root directory. `$PYTHON` denotes the Python executable in the configured computational environment.

## 1. Configuration

Simulation parameters are specified in:

```text
config.yaml
```

Review the configuration before preparing simulation experiments.

## 2. Pilot Experiments

Pilot simulations are conducted before production simulations to evaluate computational requirements and simulation behavior.

The pilot workflow consists of preparation, simulation execution, and result collection.

After the pilot simulation jobs have completed, collect the results:

```bash
$PYTHON scripts/pilot.py \
    --config config.yaml \
    --stage collect
```

## 3. Pilot Analysis

Analyze the pilot simulation results and estimate production batching requirements:

```bash
$PYTHON scripts/pilot_analysis.py \
    --config config.yaml \
    --log-dir logs \
    --target-task-minutes 20
```

The target task duration can be adjusted according to available computational resources and scheduling requirements.

## 4. Production Simulations

### 4.1. Prepare

Generate the production simulation grid and batch assignments:

```bash
$PYTHON scripts/run.py \
    --config config.yaml \
    --stage prepare
```

### 4.2. Simulate

Execute an individual production batch:

```bash
$PYTHON scripts/run.py \
    --config config.yaml \
    --stage simulate \
    --batch-id "$BATCH_ID"
```

For large-scale production experiments, individual batches can be distributed across Slurm array tasks according to the generated batch grid.

Previously completed simulation cases are skipped automatically.

### 4.3. Collect

After all production batches have completed, aggregate the simulation results:

```bash
$PYTHON scripts/run.py \
    --config config.yaml \
    --stage collect
```

## 5. Production Outputs

Production outputs are organized under:

```text
results/production/
├── batch_grid.csv
├── simulations/
│   ├── case_00000000/
│   └── ...
└── production_summary.csv
```

Each simulation case is stored independently, supporting incremental execution and recovery from interrupted runs.

The aggregated production summary provides the input for subsequent statistical analysis and visualization.

## Current Status

- Pilot experiments and extended pilot analysis have been conducted.
- The batched production simulation framework has been implemented.
- Final production results are pending completion of the production simulations.

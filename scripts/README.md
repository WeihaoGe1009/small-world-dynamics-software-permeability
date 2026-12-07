# Simulation Scripts

This directory contains the computational components of **Software Market Localization in Small-World Networks**, including network generation, market dynamics simulation, parameter exploration, pilot experiments, and production simulations.

## Script Overview

| Script | Description |
|---|---|
| `network.py` | Generates small-world network realizations. |
| `network_metrics.py` | Calculates network-level metrics. |
| `parameter_grid.py` | Constructs parameter combinations for simulation experiments. |
| `simulation.py` | Implements the market dynamics simulation. |
| `outcome.py` | Calculates simulation outcome metrics. |
| `pilot.py` | Manages pilot simulations and result collection. |
| `pilot_analysis.py` | Analyzes pilot results and estimates computational resource requirements for production simulations. |
| `run.py` | Manages production simulation preparation, batched execution, and result collection. |
| `visualization.py` | Provides visualization functionality for simulation results. |

## Computational Workflow

### Pilot Experiments

Pilot experiments are used to evaluate simulation behavior, computational cost, and parameter-space coverage before launching production simulations.

Extended pilot analysis provides additional information for determining production batch sizes and computational resource requirements.

### Production Simulations

Production simulations are organized into three parameter sweep groups:

- Core dynamics
- Network scaling
- Update weight

The production workflow consists of three stages:

1. **Prepare:** Generate the simulation parameter grid and batch assignments.
2. **Simulate:** Execute individual batches of simulation cases.
3. **Collect:** Aggregate individual simulation results into a production summary.

The batched execution framework supports network reuse and skips simulation cases with existing `summary.json` files, allowing interrupted production runs to be resumed.

## Configuration

Simulation parameters and experiment settings are defined in the project-level `config.yaml`.

## Output Organization

Production simulation outputs are stored under `results/production/`.

Key outputs include:

- `batch_grid.csv`: Production batch assignments.
- `simulations/case_########/`: Individual simulation case outputs.
- `production_summary.csv`: Aggregated production simulation results.

Production results become available progressively as simulation batches complete.

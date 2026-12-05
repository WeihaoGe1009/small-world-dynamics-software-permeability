# small-world-dynamics-software-permeability
this is for simulation of the choice of competing software under collaborative institutions and explore the market structures


# Software Market Dynamics on Directed Small-World Networks

## Implementation Structure

| File | Function |
|---|---|
| config.yaml | Model parameters and simulation settings |
| network.py | Directed Watts–Strogatz network generation |
| network_metrics.py | Topology characterization and case filtering |
| parameter_grid.py | Parameter combination generation |
| simulation.py | State initialization and stochastic dynamics |
| outcome.py | Entropy and software share calculations |
| pilot.py | Preliminary simulations and computational cost estimation |
| run.py | Production Monte Carlo simulations |
| visualization.py | Stacked area plots, entropy trajectories, and phase diagrams |

## Implementation Principles

### Network Topology

- Use only the directed Watts–Strogatz network family.
- Retain the full rewiring probability range [0, 1].
- Use regular and fully rewired networks as reference cases.
- Preserve the total number of edges and individual node out-degrees during rewiring.
- Allow directed cycles of length >= 3.
- Prohibit reciprocal edges between distinct nodes.
- Exclude inertia self-edges from topology characterization.
- Characterize networks using:
  - Directed clustering coefficient.
  - Mean directed path length.
  - Directed global efficiency.
  - Largest strongly connected component fraction.
- Perform topology filtering based on measured network properties rather than rewiring probability alone.
- Separate network generation from dynamic simulations.
- Reuse network realizations across different dynamic parameter combinations.

### Model Dynamics

- Focus on the regime M << N, where M is the number of competing software products and N is the number of institutions.
- Keep mean in-degree comparable across different network sizes.
- Represent inertia as a probabilistic self-edge based on the current state.
- Do not anchor institutions to their initial states.
- Assign equal weight w to all software requests.
- Sample software requests using softmax probabilities.
- Apply synchronous state updates.
- Apply L2 normalization after each update.
- Introduce no explicit temporal decay.
- Initialize institutions independently using M+1 equally probable states:
  - M single-software preference states.
  - One uniform no-preference state.
- Use the original stochastic model for Monte Carlo simulations rather than the deterministic mean-field approximation.

### Outcome Characterization

- Institutional software share: squared state-vector components.
- Global software share: mean institutional software share.
- Normalized global entropy.
- Normalized mean institutional entropy.
- Retain complete entropy time series.
- Retain global software share time series.
- Use stacked area plots to visualize market dynamics.
- Do not impose a predetermined convergence criterion.
- Do not impose a predetermined temporal averaging window.

### Pilot-Dependent Decisions

Determine the following based on pilot simulations:

- Simulation duration.
- Number of network realizations.
- Number of independent dynamic realizations per network.
- Topology filtering thresholds.
- Production parameter grid and resolution.
- Necessity and window size of temporal averaging.
- Computational resource requirements.


## Pilot Run

The pilot simulations are designed to characterize network topology, investigate the time scales of stochastic software preference dynamics, and estimate computational resource requirements before production Monte Carlo simulations.

### Configuration and Submission Scripts

| File | Description |
|---|---|
| `config.yaml` | Defines model parameters, network generation settings, pilot configurations, and data recording options. |
| `pilot_prepare.sh` | Submits the network preparation and topology characterization job. |
| `pilot_array.sh` | Executes individual stochastic simulation cases through Slurm job arrays. |
| `submit_pilot.sh` | Reads the generated simulation grid and submits multiple Slurm job arrays within scheduler limits. |

### Execution Workflow

All commands should be executed from the project root directory.

#### Step 1: Network Preparation

Generate network realizations, calculate topology metrics, perform case filtering if enabled, and construct the simulation parameter grid.

```bash
mkdir -p logs

sbatch pilot_prepare.sh
```

#### Step 2: Submit Pilot Simulations

After the network preparation job has completed successfully, submit the pilot simulations.

```bash
bash submit_pilot.sh config.yaml
```

The submission script determines the number of simulation cases directly from the generated simulation grid.

Under the initial pilot configuration, 2,880 simulation cases are divided into three Slurm job arrays:

| Array | Offset | Array Task IDs | Combination IDs |
|---|---:|---|---|
| 1 | 0 | 0–999 | 0–999 |
| 2 | 1000 | 0–999 | 1000–1999 |
| 3 | 2000 | 0–879 | 2000–2879 |

The actual number of arrays depends on the configuration and topology filtering results.

#### Step 3: Collect Pilot Results

After the simulation jobs have completed, collect the individual case summaries.

```bash
python scripts/pilot.py \
    --config config.yaml \
    --stage collect
```

The collection stage generates a consolidated summary and identifies incomplete simulation cases.

### Output Files

All pilot outputs are stored under `results/pilot/` by default.

| Output | Description |
|---|---|
| `grids/network_grid.csv` | Network parameters, measured topology metrics, and filtering results. |
| `grids/dynamics_grid.csv` | Dynamic model parameter combinations. |
| `grids/simulation_grid.csv` | Individual simulation cases and random seeds. |
| `grids/reference_metrics.csv` | Reference topology metrics from fully rewired networks. |
| `networks/` | Saved network realizations. |
| `simulations/` | Individual simulation trajectories, institutional states, and completion metadata. |
| `preparation_summary.json` | Network preparation statistics and runtime. |
| `submitted_jobs.tsv` | Submitted Slurm job IDs and corresponding case ranges. |
| `pilot_summary.csv` | Consolidated simulation outcomes and computational resource measurements. |
| `incomplete_cases.csv` | Simulation cases without completion records. |

### Implementation Notes

- Network generation and topology characterization are performed independently of the dynamic simulations.
- Network realizations are reused across different dynamic parameter combinations.
- Each simulation case uses one CPU core and does not require GPU resources.
- Implicit multithreading in numerical libraries is disabled to prevent CPU oversubscription.
- Slurm job arrays use offsets to accommodate scheduler array-size limits.
- The concurrency limit applies independently to each submitted job array.
- Each simulation case writes its results to a separate directory.
- Completed simulation cases are skipped by default.
- Completion metadata is written only after simulation results have been saved.
- Full entropy and global software share time series are retained under the default recording configuration.
- No convergence criterion, early stopping rule, or temporal averaging window is imposed during the pilot simulations.
- Simulation runtime and peak resident memory are recorded for production resource planning.
- Simulation duration, realization counts, topology filtering thresholds, and production parameter resolution will be determined from pilot results.
- Memory and walltime requests are preliminary and may be adjusted following pilot analysis.
- Slurm account, partition, and Python environment settings should be configured for the target HPC system.
- A new output directory should be used when changing the parameter grid to avoid conflicts with previously assigned combination IDs.


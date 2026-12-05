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


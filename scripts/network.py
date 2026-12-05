
"""Directed Watts-Strogatz network generation."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DirectedNetwork:
    N: int
    R: int
    xi: float
    seed: int

    # Shape: (n_edges, 2)
    # Each row represents source -> target
    edges: np.ndarray

    in_degree: np.ndarray
    out_degree: np.ndarray

    n_rewire_attempts: int
    n_rewired: int

    @property
    def n_edges(self):
        return len(self.edges)

    @property
    def density(self):
        return self.n_edges / (self.N * (self.N - 1))

    @property
    def mean_in_degree(self):
        return self.in_degree.mean()

    @property
    def mean_out_degree(self):
        return self.out_degree.mean()

    @property
    def realized_rewiring_fraction(self):
        return self.n_rewired / self.n_edges


def validate_parameters(N, R, xi):
    """Validate network generation parameters."""

    if N < 3:
        raise ValueError("N must be at least 3.")

    if R < 1:
        raise ValueError("R must be positive.")

    if 2 * R >= N:
        raise ValueError("The network requires 2R < N.")

    if not 0.0 <= xi <= 1.0:
        raise ValueError("xi must be between 0 and 1.")


def generate_directed_ring(N, R, rng):
    """
    Generate a directed ring lattice.

    Each unordered neighboring pair is connected
    by exactly one randomly oriented edge.
    """

    edges = np.empty((N * R, 2), dtype=np.int64)

    idx = 0

    for i in range(N):
        for offset in range(1, R + 1):

            j = (i + offset) % N

            if rng.random() < 0.5:
                edges[idx] = (i, j)
            else:
                edges[idx] = (j, i)

            idx += 1

    return edges


def build_neighbor_sets(N, edges):
    """Build undirected neighbor sets for edge validation."""

    neighbors = [set() for _ in range(N)]

    for source, target in edges:

        neighbors[source].add(target)
        neighbors[target].add(source)

    return neighbors


def sample_new_target(
    source,
    neighbors,
    N,
    rng,
    max_trials=100,
):
    """
    Sample a target that is not currently connected
    to the source in either direction.

    Return None if no valid target exists.
    """

    excluded = neighbors[source]

    if len(excluded) >= N - 1:
        return None

    # Efficient rejection sampling for sparse networks
    for _ in range(max_trials):

        candidate = int(rng.integers(N))

        if candidate == source:
            continue

        if candidate in excluded:
            continue

        return candidate

    # Fallback for relatively dense networks
    candidates = [
        node
        for node in range(N)
        if node != source
        and node not in excluded
    ]

    if not candidates:
        return None

    return int(rng.choice(candidates))


def rewire_edges(N, edges, xi, rng):
    """
    Rewire edge targets with probability xi.

    Preserve:
        - Total edge count
        - Individual node out-degree

    Prohibit:
        - Self-loops
        - Duplicate edges
        - Reciprocal edges

    Directed cycles of length >= 3 are allowed.
    """

    edges = edges.copy()

    neighbors = build_neighbor_sets(N, edges)

    n_attempts = 0
    n_rewired = 0

    # Randomize processing order to avoid
    # systematic dependence on node labels.
    edge_order = rng.permutation(len(edges))

    for idx in edge_order:

        if rng.random() >= xi:
            continue

        n_attempts += 1

        source, old_target = edges[idx]

        # Sample before removing the original edge,
        # ensuring that the target actually changes.
        new_target = sample_new_target(
            source=source,
            neighbors=neighbors,
            N=N,
            rng=rng,
        )

        if new_target is None:
            continue

        # Remove the original connection
        neighbors[source].remove(old_target)
        neighbors[old_target].remove(source)

        # Add the new connection
        neighbors[source].add(new_target)
        neighbors[new_target].add(source)

        edges[idx, 1] = new_target

        n_rewired += 1

    return edges, n_attempts, n_rewired


def calculate_degrees(N, edges):
    """Calculate directed in-degree and out-degree."""

    out_degree = np.bincount(
        edges[:, 0],
        minlength=N,
    )

    in_degree = np.bincount(
        edges[:, 1],
        minlength=N,
    )

    return in_degree, out_degree


def validate_network(N, R, edges, original_out_degree):
    """Validate the structural constraints."""

    if len(edges) != N * R:
        raise ValueError("Incorrect number of edges.")

    edge_set = {
        (int(i), int(j))
        for i, j in edges
    }

    if len(edge_set) != len(edges):
        raise ValueError("Duplicate edges detected.")

    for i, j in edge_set:

        if i == j:
            raise ValueError("Self-loop detected.")

        if (j, i) in edge_set:
            raise ValueError("Reciprocal edges detected.")

    _, out_degree = calculate_degrees(N, edges)

    if not np.array_equal(
        out_degree,
        original_out_degree,
    ):
        raise ValueError(
            "Out-degree was not preserved."
        )


def generate_network(N, R, xi, seed=42):
    """
    Generate a directed Watts-Strogatz network.

    Parameters
    ----------
    N : int
        Number of institutions.

    R : int
        Initial ring neighborhood radius.
        Also the mean in-degree and out-degree.

    xi : float
        Edge rewiring probability.

    seed : int
        Random seed.

    Returns
    -------
    DirectedNetwork
    """

    validate_parameters(N, R, xi)

    rng = np.random.default_rng(seed)

    initial_edges = generate_directed_ring(
        N=N,
        R=R,
        rng=rng,
    )

    _, original_out_degree = calculate_degrees(
        N,
        initial_edges,
    )

    edges, n_attempts, n_rewired = rewire_edges(
        N=N,
        edges=initial_edges,
        xi=xi,
        rng=rng,
    )

    validate_network(
        N=N,
        R=R,
        edges=edges,
        original_out_degree=original_out_degree,
    )

    in_degree, out_degree = calculate_degrees(
        N,
        edges,
    )

    return DirectedNetwork(
        N=N,
        R=R,
        xi=xi,
        seed=seed,
        edges=edges,
        in_degree=in_degree,
        out_degree=out_degree,
        n_rewire_attempts=n_attempts,
        n_rewired=n_rewired,
    )

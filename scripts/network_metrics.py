
"""Topology characterization for directed small-world networks."""

from dataclasses import dataclass, asdict

import numpy as np
import networkx as nx

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


@dataclass
class NetworkMetrics:

    N: int
    R: int
    xi: float
    seed: int

    n_edges: int
    density: float

    mean_in_degree: float
    mean_out_degree: float

    std_in_degree: float
    std_out_degree: float

    directed_clustering_coefficient: float
    mean_directed_path_length: float
    directed_global_efficiency: float

    reachable_pair_fraction: float

    n_strongly_connected_components: int
    largest_scc_fraction: float

    realized_rewiring_fraction: float

    relative_clustering: float = np.nan
    relative_path_length: float = np.nan

    def to_dict(self):
        return asdict(self)


def build_directed_graph(network):
    """Convert the edge list into a NetworkX directed graph."""

    G = nx.DiGraph()

    G.add_nodes_from(range(network.N))
    G.add_edges_from(network.edges.tolist())

    return G


def build_sparse_adjacency(network):
    """Build a sparse directed adjacency matrix."""

    sources = network.edges[:, 0]
    targets = network.edges[:, 1]

    data = np.ones(
        network.n_edges,
        dtype=np.float64,
    )

    return csr_matrix(
        (data, (sources, targets)),
        shape=(network.N, network.N),
    )


def calculate_clustering(G):
    """
    Mean directed clustering coefficient.

    Include nodes with zero clustering coefficient.
    """

    return float(
        nx.average_clustering(
            G,
            count_zeros=True,
        )
    )


def calculate_connectivity(G):
    """Calculate strongly connected component statistics."""

    component_sizes = [
        len(component)
        for component in nx.strongly_connected_components(G)
    ]

    n_components = len(component_sizes)

    largest_fraction = (
        max(component_sizes) / G.number_of_nodes()
    )

    return n_components, largest_fraction


def calculate_directed_distances(
    adjacency,
    batch_size=128,
):
    """
    Calculate:

        - Mean directed path length among reachable pairs
        - Directed global efficiency
        - Reachable ordered-pair fraction

    Unreachable pairs contribute zero to global efficiency.
    Self-pairs are excluded from all calculations.
    """

    N = adjacency.shape[0]

    if N < 2:
        raise ValueError("At least two nodes are required.")

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    n_possible_pairs = N * (N - 1)

    n_reachable_pairs = 0
    distance_sum = 0.0
    inverse_distance_sum = 0.0

    for start in range(0, N, batch_size):

        stop = min(start + batch_size, N)

        source_indices = np.arange(start, stop)

        distances = shortest_path(
            csgraph=adjacency,
            method="D",
            directed=True,
            unweighted=True,
            indices=source_indices,
        )

        # Exclude unreachable pairs and self-pairs.
        valid = (
            np.isfinite(distances)
            & (distances > 0)
        )

        valid_distances = distances[valid]

        n_reachable_pairs += valid_distances.size

        distance_sum += valid_distances.sum()

        inverse_distance_sum += (
            1.0 / valid_distances
        ).sum()

    if n_reachable_pairs > 0:

        mean_path_length = (
            distance_sum / n_reachable_pairs
        )

    else:

        mean_path_length = np.nan

    global_efficiency = (
        inverse_distance_sum / n_possible_pairs
    )

    reachable_fraction = (
        n_reachable_pairs / n_possible_pairs
    )

    return {
        "mean_directed_path_length": float(
            mean_path_length
        ),
        "directed_global_efficiency": float(
            global_efficiency
        ),
        "reachable_pair_fraction": float(
            reachable_fraction
        ),
    }


def characterize_network(
    network,
    batch_size=128,
):
    """Calculate all topology metrics for one network."""

    G = build_directed_graph(network)

    adjacency = build_sparse_adjacency(network)

    clustering = calculate_clustering(G)

    n_scc, largest_scc_fraction = (
        calculate_connectivity(G)
    )

    distance_metrics = calculate_directed_distances(
        adjacency,
        batch_size=batch_size,
    )

    return NetworkMetrics(

        N=network.N,
        R=network.R,
        xi=network.xi,
        seed=network.seed,

        n_edges=network.n_edges,
        density=network.density,

        mean_in_degree=float(
            network.mean_in_degree
        ),

        mean_out_degree=float(
            network.mean_out_degree
        ),

        std_in_degree=float(
            network.in_degree.std()
        ),

        std_out_degree=float(
            network.out_degree.std()
        ),

        directed_clustering_coefficient=clustering,

        mean_directed_path_length=distance_metrics[
            "mean_directed_path_length"
        ],

        directed_global_efficiency=distance_metrics[
            "directed_global_efficiency"
        ],

        reachable_pair_fraction=distance_metrics[
            "reachable_pair_fraction"
        ],

        n_strongly_connected_components=n_scc,

        largest_scc_fraction=largest_scc_fraction,

        realized_rewiring_fraction=(
            network.realized_rewiring_fraction
        ),
    )


def calculate_reference_metrics(
    reference_metrics,
):
    """
    Calculate reference averages for fully rewired
    networks with matching N and R.
    """

    if not reference_metrics:
        raise ValueError("No reference networks provided.")

    N = reference_metrics[0].N
    R = reference_metrics[0].R

    for metrics in reference_metrics:

        if metrics.N != N or metrics.R != R:
            raise ValueError(
                "Reference networks must share N and R."
            )

        if not np.isclose(metrics.xi, 1.0):
            raise ValueError(
                "Reference networks must have xi = 1."
            )

    C_values = [
        m.directed_clustering_coefficient
        for m in reference_metrics
    ]

    L_values = [
        m.mean_directed_path_length
        for m in reference_metrics
    ]

    return {
        "N": N,
        "R": R,
        "n_reference_networks": len(reference_metrics),
        "C_reference": float(np.mean(C_values)),
        "L_reference": float(np.nanmean(L_values)),
    }


def apply_reference_metrics(
    metrics,
    reference,
):
    """Calculate relative topology metrics."""

    if (
        metrics.N != reference["N"]
        or metrics.R != reference["R"]
    ):
        raise ValueError(
            "Network and reference must share N and R."
        )

    C_ref = reference["C_reference"]
    L_ref = reference["L_reference"]

    if np.isfinite(C_ref) and C_ref > 0:

        metrics.relative_clustering = (
            metrics.directed_clustering_coefficient
            / C_ref
        )

    else:

        metrics.relative_clustering = np.nan

    if np.isfinite(L_ref) and L_ref > 0:

        metrics.relative_path_length = (
            metrics.mean_directed_path_length
            / L_ref
        )

    else:

        metrics.relative_path_length = np.nan

    return metrics


def filter_network(
    metrics,
    filtering_config,
):
    """
    Evaluate topology filtering criteria.

    Return
    ------
    accepted : bool
    reasons : list[str]
        Reasons for rejecting the network.
    """

    if not filtering_config.get("enabled", False):
        return True, []

    retain_reference = filtering_config.get(
        "retain_reference_networks",
        True,
    )

    if retain_reference:

        if (
            np.isclose(metrics.xi, 0.0)
            or np.isclose(metrics.xi, 1.0)
        ):
            return True, []

    reasons = []

    criteria = [
        (
            "relative_clustering",
            "min_relative_clustering",
            "min",
        ),
        (
            "relative_path_length",
            "max_relative_path_length",
            "max",
        ),
        (
            "directed_global_efficiency",
            "min_global_efficiency",
            "min",
        ),
        (
            "largest_scc_fraction",
            "min_largest_scc_fraction",
            "min",
        ),
    ]

    for metric_name, config_key, direction in criteria:

        threshold = filtering_config.get(config_key)

        if threshold is None:
            continue

        value = getattr(metrics, metric_name)

        if not np.isfinite(value):

            reasons.append(
                f"{metric_name}: undefined"
            )

            continue

        if direction == "min" and value < threshold:

            reasons.append(
                f"{metric_name}: "
                f"{value:.6g} < {threshold}"
            )

        elif direction == "max" and value > threshold:

            reasons.append(
                f"{metric_name}: "
                f"{value:.6g} > {threshold}"
            )

    return len(reasons) == 0, reasons

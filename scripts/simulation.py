
"""Stochastic software preference dynamics."""

from dataclasses import dataclass
from typing import Optional, Callable

import numpy as np


@dataclass
class SimulationResult:

    N: int
    M: int

    p: float
    beta: float
    w: float

    n_steps: int
    seed: int

    initial_states: np.ndarray
    final_states: np.ndarray

    recorded_steps: np.ndarray

    global_software_shares: np.ndarray
    global_entropy: np.ndarray
    mean_institutional_entropy: np.ndarray

    institutional_state_trajectory: Optional[np.ndarray]


def validate_parameters(N, M, p, beta, w):

    if N < 1:
        raise ValueError("N must be positive.")

    if M < 2:
        raise ValueError("M must be at least 2.")

    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1.")

    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative.")

    if not np.isfinite(w) or w <= 0:
        raise ValueError("w must be finite and positive.")


def initialize_states(N, M, rng):
    """
    Initialize institutions independently using
    M+1 equally probable initial states.

    States 0,...,M-1:
        Single-software preference.

    State M:
        Uniform no-preference state.
    """

    initial_types = rng.integers(
        low=0,
        high=M + 1,
        size=N,
    )

    states = np.zeros(
        (N, M),
        dtype=np.float64,
    )

    single_preference = initial_types < M

    rows = np.flatnonzero(single_preference)

    states[
        rows,
        initial_types[rows],
    ] = 1.0

    states[~single_preference, :] = (
        1.0 / np.sqrt(M)
    )

    return states


def calculate_softmax(states, beta):
    """
    Calculate numerically stable softmax probabilities.

    Softmax is applied independently to each institution.
    """

    centered = states - states.max(
        axis=1,
        keepdims=True,
    )

    logits = beta * centered

    exp_logits = np.exp(logits)

    return exp_logits / exp_logits.sum(
        axis=1,
        keepdims=True,
    )


def calculate_cumulative_probabilities(probabilities):
    """Convert categorical probabilities into CDFs."""

    cumulative = np.cumsum(
        probabilities,
        axis=1,
    )

    # Avoid floating-point rounding errors.
    cumulative[:, -1] = 1.0

    return cumulative


def sample_software_requests(
    cumulative,
    sources,
    rng,
):
    """
    Independently sample one software request
    for each listed source.

    Repeated source indices represent independent
    requests originating from the same institution.
    """

    if len(sources) == 0:

        return np.empty(
            0,
            dtype=np.int64,
        )

    random_values = rng.random(
        len(sources)
    )

    source_cumulative = cumulative[sources]

    requested_software = np.sum(
        random_values[:, None]
        >= source_cumulative,
        axis=1,
    )

    return requested_software.astype(
        np.int64,
        copy=False,
    )


def aggregate_external_requests(
    cumulative,
    sources,
    targets,
    N,
    M,
    rng,
):
    """
    Aggregate software requests from external edges.

    Each active edge contributes exactly one request.
    """

    requested_software = sample_software_requests(
        cumulative=cumulative,
        sources=sources,
        rng=rng,
    )

    # Encode institution-software pairs as flat indices.
    flat_indices = (
        targets * M + requested_software
    )

    request_counts = np.bincount(
        flat_indices,
        minlength=N * M,
    )

    return request_counts.reshape(N, M)


def add_inertia_requests(
    request_counts,
    cumulative,
    p,
    rng,
):
    """
    Independently activate inertia self-edges.

    Active institutions sample a software request
    according to their current preference state.
    """

    N = request_counts.shape[0]

    if p == 0.0:
        return request_counts

    if p == 1.0:

        active_nodes = np.arange(
            N,
            dtype=np.int64,
        )

    else:

        active_nodes = np.flatnonzero(
            rng.random(N) < p
        )

    if len(active_nodes) == 0:
        return request_counts

    requested_software = sample_software_requests(
        cumulative=cumulative,
        sources=active_nodes,
        rng=rng,
    )

    request_counts[
        active_nodes,
        requested_software,
    ] += 1

    return request_counts


def update_states(
    states,
    request_counts,
    w,
):
    """
    Apply synchronous additive updates
    followed by L2 normalization.

    Institutions receiving no requests
    retain their current states.
    """

    updated = states.copy()

    active_nodes = (
        request_counts.sum(axis=1) > 0
    )

    if not np.any(active_nodes):
        return updated

    active_states = (
        states[active_nodes]
        + w * request_counts[active_nodes]
    )

    norms = np.linalg.norm(
        active_states,
        axis=1,
        keepdims=True,
    )

    updated[active_nodes] = (
        active_states / norms
    )

    return updated


def simulation_step(
    states,
    sources,
    targets,
    p,
    beta,
    w,
    rng,
):
    """Perform one synchronous stochastic time step."""

    N, M = states.shape

    probabilities = calculate_softmax(
        states,
        beta,
    )

    cumulative = calculate_cumulative_probabilities(
        probabilities
    )

    request_counts = aggregate_external_requests(
        cumulative=cumulative,
        sources=sources,
        targets=targets,
        N=N,
        M=M,
        rng=rng,
    )

    request_counts = add_inertia_requests(
        request_counts=request_counts,
        cumulative=cumulative,
        p=p,
        rng=rng,
    )

    return update_states(
        states=states,
        request_counts=request_counts,
        w=w,
    )


def validate_states(states, N, M):
    """Validate externally supplied initial states."""

    states = np.asarray(
        states,
        dtype=np.float64,
    )

    if states.shape != (N, M):
        raise ValueError(
            f"Expected state shape {(N, M)}, "
            f"received {states.shape}."
        )

    if not np.all(np.isfinite(states)):
        raise ValueError(
            "States contain non-finite values."
        )

    if np.any(states < 0):
        raise ValueError(
            "States must be nonnegative."
        )

    norms = np.linalg.norm(
        states,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError(
            "States must have unit L2 norm."
        )

    return states.copy()


def get_recorded_steps(
    n_steps,
    recording_interval,
):
    """
    Always record t=0 and t=n_steps,
    regardless of recording interval.
    """

    steps = np.arange(
        0,
        n_steps + 1,
        recording_interval,
        dtype=np.int64,
    )

    if steps[-1] != n_steps:

        steps = np.append(
            steps,
            n_steps,
        )

    return steps


def run_simulation(
    network,
    M,
    p,
    beta,
    w,
    n_steps,
    seed,
    outcome_function: Callable,
    recording_interval=1,
    save_state_trajectory=False,
    initial_states=None,
):
    """
    Run one independent stochastic realization.

    Parameters
    ----------
    network:
        DirectedNetwork object from network.py.

    outcome_function:
        Callable accepting an N x M state matrix.

        Returns:
            global_software_shares,
            normalized_global_entropy,
            normalized_mean_institutional_entropy

    initial_states:
        Optional externally supplied state matrix.

    save_state_trajectory:
        If True, retain institutional states
        at every recorded time step.
    """

    N = network.N

    validate_parameters(
        N=N,
        M=M,
        p=p,
        beta=beta,
        w=w,
    )

    if n_steps < 1:
        raise ValueError(
            "n_steps must be positive."
        )

    if recording_interval < 1:
        raise ValueError(
            "recording_interval must be positive."
        )

    rng = np.random.default_rng(seed)

    if initial_states is None:

        states = initialize_states(
            N=N,
            M=M,
            rng=rng,
        )

    else:

        states = validate_states(
            states=initial_states,
            N=N,
            M=M,
        )

    initial_states = states.copy()

    sources = network.edges[:, 0]
    targets = network.edges[:, 1]

    recorded_steps = get_recorded_steps(
        n_steps=n_steps,
        recording_interval=recording_interval,
    )

    n_records = len(recorded_steps)

    global_shares = np.empty(
        (n_records, M),
        dtype=np.float64,
    )

    global_entropy = np.empty(
        n_records,
        dtype=np.float64,
    )

    mean_institutional_entropy = np.empty(
        n_records,
        dtype=np.float64,
    )

    if save_state_trajectory:

        state_trajectory = np.empty(
            (n_records, N, M),
            dtype=np.float64,
        )

    else:

        state_trajectory = None

    def record_state(index):

        shares, H_G, H_I = outcome_function(
            states
        )

        global_shares[index] = shares

        global_entropy[index] = H_G

        mean_institutional_entropy[index] = H_I

        if state_trajectory is not None:

            state_trajectory[index] = states

    # Record initial state.
    record_state(0)

    record_index = 1

    for t in range(1, n_steps + 1):

        states = simulation_step(
            states=states,
            sources=sources,
            targets=targets,
            p=p,
            beta=beta,
            w=w,
            rng=rng,
        )

        if (
            record_index < n_records
            and t == recorded_steps[record_index]
        ):

            record_state(record_index)

            record_index += 1

    return SimulationResult(

        N=N,
        M=M,

        p=p,
        beta=beta,
        w=w,

        n_steps=n_steps,
        seed=seed,

        initial_states=initial_states,
        final_states=states.copy(),

        recorded_steps=recorded_steps,

        global_software_shares=global_shares,

        global_entropy=global_entropy,

        mean_institutional_entropy=(
            mean_institutional_entropy
        ),

        institutional_state_trajectory=(
            state_trajectory
        ),
    )

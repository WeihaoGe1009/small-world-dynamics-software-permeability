
"""Outcome characterization for software market dynamics."""

import numpy as np

from scipy.special import xlogy


def calculate_institutional_shares(states):
    """
    Calculate institutional software shares.

    s_ik = x_ik ** 2

    Each institution has unit L2 norm, so its
    software shares sum to one.
    """

    return np.square(states)


def calculate_global_shares(institutional_shares):
    """
    Calculate global software shares.

    Every institution contributes equally,
    regardless of its network degree.
    """

    return institutional_shares.mean(axis=0)


def calculate_entropy(shares, axis=-1, normalize=True):
    """
    Calculate Shannon entropy.

    Supports individual probability vectors
    and arrays of probability vectors.

    Uses xlogy to handle 0 * log(0) correctly.
    """

    entropy = -np.sum(
        xlogy(shares, shares),
        axis=axis,
    )

    if normalize:

        M = shares.shape[axis]

        if M < 2:
            raise ValueError(
                "Normalized entropy requires M >= 2."
            )

        entropy = entropy / np.log(M)

        # Remove minor floating-point errors
        # at the theoretical boundaries.
        entropy = np.clip(
            entropy,
            0.0,
            1.0,
        )

    return entropy


def calculate_global_entropy(
    global_shares,
    normalize=True,
):
    """Calculate global software market entropy."""

    return float(
        calculate_entropy(
            global_shares,
            axis=-1,
            normalize=normalize,
        )
    )


def calculate_institutional_entropies(
    institutional_shares,
    normalize=True,
):
    """Calculate entropy for each institution."""

    return calculate_entropy(
        institutional_shares,
        axis=1,
        normalize=normalize,
    )


def calculate_mean_institutional_entropy(
    institutional_shares,
    normalize=True,
):
    """Calculate mean institutional entropy."""

    institutional_entropies = (
        calculate_institutional_entropies(
            institutional_shares,
            normalize=normalize,
        )
    )

    return float(
        institutional_entropies.mean()
    )


def calculate_outcomes(states):
    """
    Calculate outcomes for one simulation time step.

    Compatible with outcome_function in simulation.py.

    Parameters
    ----------
    states : np.ndarray
        State matrix with shape (N, M).
        Each row is nonnegative and has unit L2 norm.

    Returns
    -------
    global_shares : np.ndarray
        Global software shares, shape (M,).

    global_entropy : float
        Normalized global entropy.

    mean_institutional_entropy : float
        Normalized mean institutional entropy.
    """

    institutional_shares = (
        calculate_institutional_shares(states)
    )

    global_shares = calculate_global_shares(
        institutional_shares
    )

    global_entropy = calculate_global_entropy(
        global_shares,
        normalize=True,
    )

    mean_institutional_entropy = (
        calculate_mean_institutional_entropy(
            institutional_shares,
            normalize=True,
        )
    )

    return (
        global_shares,
        global_entropy,
        mean_institutional_entropy,
    )


"""Parameter grid generation for software market simulations."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


NETWORK_KEYS = (
    "N",
    "R",
    "xi",
)

DYNAMICS_KEYS = (
    "M",
    "p",
    "beta_scaled",
    "w",
)


def load_config(config_path="config.yaml"):
    """Load the YAML configuration."""

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_parameter_ranges(config, mode="pilot"):
    """Retrieve parameter ranges for the selected mode."""

    if mode == "pilot":

        section = config["pilot"]

        network_ranges = {
            key: section[key]
            for key in NETWORK_KEYS
        }

        dynamics_ranges = {
            key: section[key]
            for key in DYNAMICS_KEYS
        }

    elif mode == "production":

        network_ranges = {
            key: config["network"][key]
            for key in NETWORK_KEYS
        }

        dynamics_ranges = {
            "M": config["market"]["M"],
            "p": config["dynamics"]["p"],
            "beta_scaled": config["dynamics"]["beta_scaled"],
            "w": config["dynamics"]["w"],
        }

    else:
        raise ValueError(
            f"Invalid simulation mode: {mode}"
        )

    return network_ranges, dynamics_ranges


def validate_network_parameters(N, R, xi):
    """Check network parameter constraints."""

    return (
        N >= 3
        and R >= 1
        and 2 * R < N
        and 0.0 <= xi <= 1.0
    )


def validate_dynamics_parameters(
    M,
    p,
    beta_scaled,
    w,
):
    """Check dynamic model parameter constraints."""

    return (
        M >= 2
        and 0.0 <= p <= 1.0
        and beta_scaled >= 0.0
        and w > 0.0
        and np.isfinite(beta_scaled)
        and np.isfinite(w)
    )


def generate_network_grid(network_ranges):
    """Generate valid network parameter combinations."""

    rows = []

    combinations = product(
        network_ranges["N"],
        network_ranges["R"],
        network_ranges["xi"],
    )

    for N, R, xi in combinations:

        if not validate_network_parameters(N, R, xi):
            continue

        rows.append({
            "network_combination_id": len(rows),
            "N": int(N),
            "R": int(R),
            "xi": float(xi),
            "n_edges": int(N * R),
            "mean_in_degree": int(R),
            "mean_out_degree": int(R),
        })

    return pd.DataFrame(rows)


def generate_dynamics_grid(dynamics_ranges):
    """Generate valid dynamic parameter combinations."""

    rows = []

    combinations = product(
        dynamics_ranges["M"],
        dynamics_ranges["p"],
        dynamics_ranges["beta_scaled"],
        dynamics_ranges["w"],
    )

    for M, p, beta_scaled, w in combinations:

        if not validate_dynamics_parameters(
            M,
            p,
            beta_scaled,
            w,
        ):
            continue

        beta = beta_scaled * np.sqrt(M)

        rows.append({
            "dynamics_combination_id": len(rows),
            "M": int(M),
            "p": float(p),
            "beta_scaled": float(beta_scaled),
            "beta": float(beta),
            "w": float(w),
        })

    return pd.DataFrame(rows)


def get_run_settings(config, mode):
    """Retrieve simulation duration and realization counts."""

    settings = config[mode]

    required_keys = (
        "n_steps",
        "n_network_realizations",
        "n_dynamic_realizations",
    )

    result = {}

    for key in required_keys:

        value = settings.get(key)

        if value is None:
            raise ValueError(
                f"{mode}.{key} has not been determined."
            )

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(
                f"{mode}.{key} must be a positive integer."
            )

        result[key] = value

    return result


def derive_seed(master_seed, namespace, *indices):
    """
    Derive a reproducible random seed.

    Separate namespaces prevent network generation
    and dynamic simulations from sharing RNG streams.
    """

    seed_sequence = np.random.SeedSequence([
        int(master_seed),
        int(namespace),
        *[int(index) for index in indices],
    ])

    return int(
        seed_sequence.generate_state(
            1,
            dtype=np.uint64,
        )[0]
    )


def generate_network_realizations(
    network_grid,
    n_realizations,
    master_seed,
):
    """Generate network realization IDs and seeds."""

    rows = []

    for row in network_grid.to_dict("records"):

        combination_id = row["network_combination_id"]

        for realization in range(n_realizations):

            network_seed = derive_seed(
                master_seed,
                0,
                combination_id,
                realization,
            )

            rows.append({
                **row,
                "network_id": len(rows),
                "network_realization": realization,
                "network_seed": network_seed,
            })

    return pd.DataFrame(rows)


def generate_simulation_grid(
    network_realizations,
    dynamics_grid,
    n_dynamic_realizations,
    n_steps,
    master_seed,
):
    """
    Combine network realizations with dynamic parameters.

    If topology filtering has already been performed,
    only accepted networks are used.
    """

    if "accepted" in network_realizations.columns:

        network_realizations = network_realizations.loc[
            network_realizations["accepted"]
        ]

    rows = []

    network_records = network_realizations.to_dict(
        "records"
    )

    dynamics_records = dynamics_grid.to_dict(
        "records"
    )

    for network in network_records:

        for dynamics in dynamics_records:

            # General validity constraint.
            # M << N remains a parameter-design principle,
            # rather than an arbitrary filtering threshold.
            if dynamics["M"] >= network["N"]:
                continue

            for realization in range(
                n_dynamic_realizations
            ):

                dynamic_seed = derive_seed(
                    master_seed,
                    1,
                    network["network_id"],
                    dynamics["dynamics_combination_id"],
                    realization,
                )

                rows.append({
                    **network,
                    **dynamics,
                    "combination_id": len(rows),
                    "dynamic_realization": realization,
                    "dynamic_seed": dynamic_seed,
                    "n_steps": n_steps,
                })

    return pd.DataFrame(rows)


def get_combination(grid, combination_id):
    """Retrieve a simulation case by its combination ID."""

    if combination_id < 0:
        raise IndexError(
            f"Invalid combination_id: {combination_id}"
        )

    result = grid.loc[
        grid["combination_id"] == combination_id
    ]

    if len(result) != 1:
        raise IndexError(
            f"Invalid combination_id: {combination_id}"
        )

    return result.to_dict("records")[0]


def save_grid(grid, output_path):
    """Save a parameter grid to CSV."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    grid.to_csv(
        output_path,
        index=False,
    )


def generate_parameter_grids(
    config,
    mode="pilot",
):
    """Generate network and dynamics grids."""

    network_ranges, dynamics_ranges = (
        get_parameter_ranges(config, mode)
    )

    network_grid = generate_network_grid(
        network_ranges
    )

    dynamics_grid = generate_dynamics_grid(
        dynamics_ranges
    )

    settings = get_run_settings(
        config,
        mode,
    )

    master_seed = config["project"]["random_seed"]

    network_realizations = (
        generate_network_realizations(
            network_grid=network_grid,
            n_realizations=settings[
                "n_network_realizations"
            ],
            master_seed=master_seed,
        )
    )

    return network_realizations, dynamics_grid

from itertools import product


def generate_production_parameter_grid(config):
    """Expand production sweeps and deduplicate parameter combinations."""

    parameter_names = (
        "N", "M", "R", "xi", "p", "beta_scaled", "w"
    )

    sweeps = config["production"]["sweeps"]
    combinations = {}

    for sweep_name, sweep in sweeps.items():

        missing = set(parameter_names) - set(sweep)

        if missing:
            raise ValueError(
                f"Sweep {sweep_name} missing parameters: {missing}"
            )

        for values in product(
            *(sweep[name] for name in parameter_names)
        ):

            if values not in combinations:
                combinations[values] = []

            combinations[values].append(sweep_name)

    rows = []

    for values, sweep_names in sorted(combinations.items()):

        row = dict(zip(parameter_names, values))

        row["parameter_group_id"] = len(rows)

        row["beta"] = (
            row["beta_scaled"] * np.sqrt(row["M"])
        )

        row["sweeps"] = ";".join(sorted(set(sweep_names)))

        rows.append(row)

    return pd.DataFrame(rows)


def generate_production_network_grid(parameter_grid):
    """Extract unique topology parameter combinations."""

    network_grid = (
        parameter_grid[["N", "R", "xi"]]
        .drop_duplicates()
        .sort_values(["N", "R", "xi"])
        .reset_index(drop=True)
    )

    network_grid.insert(
        0,
        "network_combination_id",
        range(len(network_grid)),
    )

    return network_grid

def generate_production_simulation_grid(
    config,
    parameter_grid,
    network_realizations,
):
    """Expand production parameter groups into simulation cases."""

    n_network = int(
        config["production"]["n_network_realizations"]
    )

    n_dynamic = int(
        config["production"]["n_dynamic_realizations"]
    )

    master_seed = int(
        config["project"]["random_seed"]
    )

    rows = []

    network_groups = network_realizations.groupby(
        ["N", "R", "xi"],
        sort=False,
    )

    for parameters in parameter_grid.to_dict("records"):

        topology_key = (
            parameters["N"],
            parameters["R"],
            parameters["xi"],
        )

        networks = (
            network_groups.get_group(topology_key)
            .sort_values("network_id")
        )

        if len(networks) != n_network:
            raise ValueError(
                f"Unexpected number of network realizations "
                f"for {topology_key}: {len(networks)} "
                f"(expected {n_network})"
            )

        for network in networks.to_dict("records"):

            network_id = int(network["network_id"])

            for dynamic_id in range(n_dynamic):

                seed_sequence = np.random.SeedSequence(
                    [
                        master_seed,
                        202,
                        int(parameters["parameter_group_id"]),
                        network_id,
                        dynamic_id,
                    ]
                )

                dynamic_seed = int(
                    seed_sequence.generate_state(
                        1,
                        dtype=np.uint64,
                    )[0]
                )

                row = {
                    **parameters,
                    "combination_id": len(rows),
                    "network_combination_id": int(
                        network["network_combination_id"]
                    ),
                    "network_id": network_id,
                    "network_seed": int(
                        network["network_seed"]
                    ),
                    "dynamic_realization_id": dynamic_id,
                    "dynamic_seed": dynamic_seed,
                }

                rows.append(row)

    grid = pd.DataFrame(rows)

    grid["network_seed"] = grid["network_seed"].astype(
        np.uint64
    )

    grid["dynamic_seed"] = grid["dynamic_seed"].astype(
        np.uint64
    )

    expected_cases = (
        len(parameter_grid) * n_network * n_dynamic
    )

    if len(grid) != expected_cases:
        raise RuntimeError(
            f"Generated {len(grid)} simulation cases; "
            f"expected {expected_cases}"
        )

    return grid


def main():

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config.yaml",
    )

    parser.add_argument(
        "--mode",
        choices=["pilot", "production"],
        default="pilot",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    networks, dynamics = generate_parameter_grids(
        config,
        mode=args.mode,
    )

    output_dir = (
        Path(config["project"]["output_dir"])
        / args.mode
        / "grids"
    )

    save_grid(
        networks,
        output_dir / "network_grid.csv",
    )

    save_grid(
        dynamics,
        output_dir / "dynamics_grid.csv",
    )

    print(
        f"Network realizations: {len(networks)}"
    )

    print(
        f"Dynamics combinations: {len(dynamics)}"
    )

    settings = get_run_settings(
        config,
        args.mode,
    )

    estimated_runs = (
        len(networks)
        * len(dynamics)
        * settings["n_dynamic_realizations"]
    )

    print(
        "Maximum simulation runs before filtering: "
        f"{estimated_runs}"
    )


if __name__ == "__main__":
    main()

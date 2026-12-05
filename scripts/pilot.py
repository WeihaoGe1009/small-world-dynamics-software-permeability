
"""Pilot simulations for software market dynamics."""

import argparse
import json
import os
import resource
import time

from pathlib import Path

import numpy as np
import pandas as pd

from network import (
    DirectedNetwork,
    generate_network,
)

from network_metrics import (
    characterize_network,
    calculate_reference_metrics,
    apply_reference_metrics,
    filter_network,
)

from parameter_grid import (
    load_config,
    get_run_settings,
    generate_parameter_grids,
    generate_simulation_grid,
    get_combination,
    save_grid,
)

from simulation import run_simulation
from outcome import calculate_outcomes


def get_output_dir(config):

    output_dir = (
        Path(config["project"]["output_dir"])
        / "pilot"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir


# --------------------------------------------------
# Network storage
# --------------------------------------------------


def save_network(network, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,

        N=network.N,
        R=network.R,
        xi=network.xi,

        seed=np.uint64(network.seed),

        edges=network.edges,

        in_degree=network.in_degree,
        out_degree=network.out_degree,

        n_rewire_attempts=network.n_rewire_attempts,
        n_rewired=network.n_rewired,
    )


def load_network(input_path):

    with np.load(
        input_path,
        allow_pickle=False,
    ) as data:

        return DirectedNetwork(

            N=int(data["N"]),
            R=int(data["R"]),
            xi=float(data["xi"]),
            seed=int(data["seed"]),

            edges=data["edges"],

            in_degree=data["in_degree"],
            out_degree=data["out_degree"],

            n_rewire_attempts=int(
                data["n_rewire_attempts"]
            ),

            n_rewired=int(
                data["n_rewired"]
            ),
        )


def get_network_path(output_dir, network_id):

    return (
        output_dir
        / "networks"
        / f"network_{network_id:06d}.npz"
    )


# --------------------------------------------------
# Stage 1: Prepare network realizations
# --------------------------------------------------


def prepare_networks(config, output_dir):

    network_grid, dynamics_grid = (
        generate_parameter_grids(
            config,
            mode="pilot",
        )
    )

    metrics_by_id = {}

    total_networks = len(network_grid)

    for row in network_grid.to_dict("records"):

        network_id = int(row["network_id"])

        start_time = time.perf_counter()

        network = generate_network(

            N=int(row["N"]),
            R=int(row["R"]),
            xi=float(row["xi"]),

            seed=int(row["network_seed"]),
        )

        network_path = get_network_path(
            output_dir,
            network_id,
        )

        save_network(
            network,
            network_path,
        )

        metrics = characterize_network(
            network
        )

        metrics_by_id[network_id] = metrics

        elapsed = (
            time.perf_counter() - start_time
        )

        print(
            f"Network {network_id + 1}/{total_networks}: "
            f"N={network.N}, "
            f"R={network.R}, "
            f"xi={network.xi}, "
            f"runtime={elapsed:.2f}s",
            flush=True,
        )

    return (
        network_grid,
        dynamics_grid,
        metrics_by_id,
    )


def calculate_references(metrics_by_id):

    grouped_references = {}

    for metrics in metrics_by_id.values():

        if not np.isclose(metrics.xi, 1.0):
            continue

        key = (
            metrics.N,
            metrics.R,
        )

        grouped_references.setdefault(
            key,
            [],
        ).append(metrics)

    references = {}

    for key, metrics_list in (
        grouped_references.items()
    ):

        references[key] = (
            calculate_reference_metrics(
                metrics_list
            )
        )

    return references


def characterize_and_filter(
    config,
    network_grid,
    metrics_by_id,
    references,
):

    filtering_config = (
        config["topology"]["filtering"]
    )

    rows = []

    for row in network_grid.to_dict("records"):

        network_id = int(row["network_id"])

        metrics = metrics_by_id[network_id]

        key = (
            metrics.N,
            metrics.R,
        )

        if key not in references:

            raise ValueError(
                f"No fully rewired reference "
                f"for N={key[0]}, R={key[1]}."
            )

        metrics = apply_reference_metrics(
            metrics,
            references[key],
        )

        accepted, reasons = filter_network(
            metrics,
            filtering_config,
        )

        rows.append({

            **row,
            **metrics.to_dict(),

            "accepted": accepted,

            "filter_reasons": "; ".join(
                reasons
            ),
        })

    return pd.DataFrame(rows)


def prepare_pilot(config):

    output_dir = get_output_dir(config)

    preparation_start = time.perf_counter()

    (
        network_grid,
        dynamics_grid,
        metrics_by_id,
    ) = prepare_networks(
        config,
        output_dir,
    )

    references = calculate_references(
        metrics_by_id
    )

    characterized_networks = (
        characterize_and_filter(

            config=config,
            network_grid=network_grid,

            metrics_by_id=metrics_by_id,

            references=references,
        )
    )

    settings = get_run_settings(
        config,
        mode="pilot",
    )

    simulation_grid = generate_simulation_grid(

        network_realizations=(
            characterized_networks
        ),

        dynamics_grid=dynamics_grid,

        n_dynamic_realizations=settings[
            "n_dynamic_realizations"
        ],

        n_steps=settings["n_steps"],

        master_seed=config["project"][
            "random_seed"
        ],
    )

    grids_dir = output_dir / "grids"

    save_grid(
        characterized_networks,
        grids_dir / "network_grid.csv",
    )

    save_grid(
        dynamics_grid,
        grids_dir / "dynamics_grid.csv",
    )

    save_grid(
        simulation_grid,
        grids_dir / "simulation_grid.csv",
    )

    save_grid(
        pd.DataFrame(references.values()),
        grids_dir / "reference_metrics.csv",
    )

    n_accepted = int(
        characterized_networks[
            "accepted"
        ].sum()
    )

    elapsed = (
        time.perf_counter()
        - preparation_start
    )

    summary = {

        "n_networks": len(network_grid),

        "n_accepted_networks": n_accepted,

        "n_rejected_networks": (
            len(network_grid) - n_accepted
        ),

        "n_dynamics_combinations": len(
            dynamics_grid
        ),

        "n_simulation_runs": len(
            simulation_grid
        ),

        "preparation_runtime_seconds": elapsed,
    }

    with open(
        output_dir / "preparation_summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print(
        json.dumps(summary, indent=2)
    )


# --------------------------------------------------
# Stage 2: Independent stochastic simulations
# --------------------------------------------------


def get_case_path(output_dir, combination_id):

    return (
        output_dir
        / "simulations"
        / f"case_{combination_id:08d}"
    )


def get_peak_memory_mb():
    """
    Process peak resident memory.

    Linux reports ru_maxrss in KiB.
    """

    peak_memory = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    return peak_memory / 1024.0


def save_simulation_result(
    result,
    case,
    case_dir,
    config,
    runtime,
    peak_memory,
):

    case_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trajectory = pd.DataFrame({

        "step": result.recorded_steps,

        "global_entropy": (
            result.global_entropy
        ),

        "mean_institutional_entropy": (
            result.mean_institutional_entropy
        ),
    })

    for k in range(result.M):

        trajectory[
            f"software_{k + 1}_share"
        ] = result.global_software_shares[:, k]

    trajectory.to_csv(

        case_dir / "trajectory.csv.gz",

        index=False,

        compression="gzip",
    )

    recording = config["recording"]

    state_data = {}

    if recording["initial_institutional_states"]:

        state_data["initial_states"] = (
            result.initial_states
        )

    if recording["final_institutional_states"]:

        state_data["final_states"] = (
            result.final_states
        )

    if result.institutional_state_trajectory is not None:

        state_data["state_trajectory"] = (
            result.institutional_state_trajectory
        )

        state_data["recorded_steps"] = (
            result.recorded_steps
        )

    if state_data:

        np.savez_compressed(

            case_dir / "states.npz",

            **state_data,
        )

    summary = {

        "combination_id": int(
            case["combination_id"]
        ),

        "network_id": int(
            case["network_id"]
        ),

        "N": result.N,
        "M": result.M,

        "R": int(case["R"]),
        "xi": float(case["xi"]),

        "p": result.p,
        "beta": result.beta,
        "w": result.w,

        "beta_scaled": float(
            case["beta_scaled"]
        ),

        "network_seed": int(
            case["network_seed"]
        ),

        "dynamic_seed": result.seed,

        "n_steps": result.n_steps,

        "initial_global_entropy": float(
            result.global_entropy[0]
        ),

        "initial_mean_institutional_entropy": float(
            result.mean_institutional_entropy[0]
        ),

        "final_global_entropy": float(
            result.global_entropy[-1]
        ),

        "final_mean_institutional_entropy": float(
            result.mean_institutional_entropy[-1]
        ),

        "runtime_seconds": runtime,

        "seconds_per_step": (
            runtime / result.n_steps
        ),

        "peak_memory_mb": peak_memory,

        "status": "completed",
    }

    # Write completion metadata last.
    # Atomic replacement avoids partially written summaries.
    temporary_path = case_dir / "summary.json.tmp"

    with open(temporary_path, "w") as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    os.replace(
        temporary_path,
        case_dir / "summary.json",
    )


def read_simulation_grid(output_dir):

    # Preserve large random seeds exactly.
    return pd.read_csv(

        output_dir
        / "grids"
        / "simulation_grid.csv",

        dtype={

            "network_seed": "uint64",
            "dynamic_seed": "uint64",
        },
    )


def run_pilot_case(
    config,
    combination_id,
    overwrite=False,
):

    output_dir = get_output_dir(config)

    grid = read_simulation_grid(
        output_dir
    )

    case = get_combination(
        grid,
        combination_id,
    )

    case_dir = get_case_path(
        output_dir,
        combination_id,
    )

    summary_path = case_dir / "summary.json"

    if summary_path.exists() and not overwrite:

        print(
            f"Case {combination_id} already completed."
        )

        return

    # Remove previous completion marker before rerunning.
    if summary_path.exists():
        summary_path.unlink()

    network = load_network(

        get_network_path(

            output_dir,

            int(case["network_id"]),
        )
    )

    recording = config["recording"]

    start_time = time.perf_counter()

    result = run_simulation(

        network=network,

        M=int(case["M"]),

        p=float(case["p"]),

        beta=float(case["beta"]),

        w=float(case["w"]),

        n_steps=int(case["n_steps"]),

        seed=int(case["dynamic_seed"]),

        outcome_function=calculate_outcomes,

        recording_interval=recording[
            "interval"
        ],

        save_state_trajectory=recording[
            "institutional_state_trajectory"
        ],
    )

    runtime = (
        time.perf_counter() - start_time
    )

    peak_memory = get_peak_memory_mb()

    save_simulation_result(

        result=result,

        case=case,

        case_dir=case_dir,

        config=config,

        runtime=runtime,

        peak_memory=peak_memory,
    )

    print(

        f"Completed case {combination_id}: "

        f"runtime={runtime:.2f}s, "

        f"peak_memory={peak_memory:.2f}MB",

        flush=True,
    )


# --------------------------------------------------
# Stage 3: Collect pilot summaries
# --------------------------------------------------


def collect_pilot(config):

    output_dir = get_output_dir(config)

    grid = read_simulation_grid(
        output_dir
    )

    rows = []
    incomplete = []

    for combination_id in grid["combination_id"]:

        combination_id = int(combination_id)

        summary_path = (

            get_case_path(
                output_dir,
                combination_id,
            )

            / "summary.json"
        )

        if not summary_path.exists():

            incomplete.append(combination_id)

            continue

        with open(summary_path, "r") as f:

            summary = json.load(f)

        rows.append(summary)

    summary_df = pd.DataFrame(rows)

    if not summary_df.empty:

        summary_df.to_csv(

            output_dir / "pilot_summary.csv",

            index=False,
        )

    pd.DataFrame({

        "combination_id": incomplete,

    }).to_csv(

        output_dir / "incomplete_cases.csv",

        index=False,
    )

    print(
        f"Expected cases: {len(grid)}"
    )

    print(
        f"Completed cases: {len(rows)}"
    )

    print(
        f"Incomplete cases: {len(incomplete)}"
    )

    if not summary_df.empty:

        print(

            summary_df[[
                "runtime_seconds",
                "seconds_per_step",
                "peak_memory_mb",
            ]].describe()
        )


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--config",

        default="config.yaml",
    )

    parser.add_argument(

        "--stage",

        choices=[
            "prepare",
            "simulate",
            "collect",
        ],

        required=True,
    )

    parser.add_argument(

        "--combination-id",

        type=int,

        default=None,
    )

    parser.add_argument(

        "--overwrite",

        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(
        args.config
    )

    if args.stage == "prepare":

        prepare_pilot(config)

    elif args.stage == "simulate":

        if args.combination_id is None:

            parser.error(
                "--combination-id is required "
                "for the simulate stage."
            )

        run_pilot_case(

            config=config,

            combination_id=args.combination_id,

            overwrite=args.overwrite,
        )

    elif args.stage == "collect":

        collect_pilot(config)


if __name__ == "__main__":
    main()

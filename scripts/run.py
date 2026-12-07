import argparse
import json
import time
from pathlib import Path
import csv
import math

import pandas as pd

from pilot import (
    load_network,
    get_case_path,
    get_peak_memory_mb,
    save_simulation_result,
    read_simulation_grid,
)

from simulation import run_simulation
from outcome import calculate_outcomes


from parameter_grid import (
    load_config,
    save_grid,
    generate_network_realizations,
    generate_production_parameter_grid,
    generate_production_network_grid,
    generate_production_simulation_grid,
)

from network import generate_network
from network_metrics import characterize_network

from pilot import (
    save_network,
    get_network_path,
    calculate_references,
    characterize_and_filter,
)


def get_output_dir(config):

    output_dir = (
        Path(config["project"]["output_dir"])
        / "production"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir


# --------------------------------------------------
# Stage 1: Prepare production networks and grids
# --------------------------------------------------


def prepare_production(config):

    start_time = time.perf_counter()

    output_dir = get_output_dir(config)

    grids_dir = output_dir / "grids"
    grids_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings = config["production"]

    master_seed = int(
        config["project"]["random_seed"]
    )

    if config["topology"]["filtering"]["enabled"]:
        raise ValueError(
            "Topology filtering must be disabled "
            "for the production sweeps."
        )

    # Generate deduplicated parameter groups

    parameter_grid = (
        generate_production_parameter_grid(config)
    )

    network_grid = (
        generate_production_network_grid(
            parameter_grid
        )
    )

    network_realizations = (
        generate_network_realizations(
            network_grid=network_grid,
            n_realizations=int(
                settings["n_network_realizations"]
            ),
            master_seed=master_seed,
        )
    )

    save_grid(
        parameter_grid,
        grids_dir / "parameter_grid.csv",
    )

    save_grid(
        network_grid,
        grids_dir / "network_combination_grid.csv",
    )

    print(
        f"Parameter groups: {len(parameter_grid)}",
        flush=True,
    )

    print(
        f"Network combinations: {len(network_grid)}",
        flush=True,
    )

    print(
        f"Network realizations: "
        f"{len(network_realizations)}",
        flush=True,
    )

    # Generate and characterize networks

    metrics_by_id = {}

    total_networks = len(network_realizations)

    for row in network_realizations.to_dict("records"):

        network_id = int(row["network_id"])

        network_start = time.perf_counter()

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

        metrics_by_id[network_id] = (
            characterize_network(network)
        )

        elapsed = (
            time.perf_counter() - network_start
        )

        print(
            f"Network {network_id + 1}/{total_networks}: "
            f"N={network.N}, "
            f"R={network.R}, "
            f"xi={network.xi}, "
            f"runtime={elapsed:.2f}s",
            flush=True,
        )

    # Calculate fully rewired references

    references = calculate_references(
        metrics_by_id
    )

    characterized_networks = (
        characterize_and_filter(
            config=config,
            network_grid=network_realizations,
            metrics_by_id=metrics_by_id,
            references=references,
        )
    )

    if not characterized_networks["accepted"].all():

        raise RuntimeError(
            "Unexpected rejected production networks."
        )

    save_grid(
        characterized_networks,
        grids_dir / "network_grid.csv",
    )

    save_grid(
        pd.DataFrame(references.values()),
        grids_dir / "reference_metrics.csv",
    )

    # Generate simulation cases

    print(
        "Generating production simulation grid...",
        flush=True,
    )

    simulation_grid = (
        generate_production_simulation_grid(
            config=config,
            parameter_grid=parameter_grid,
            network_realizations=characterized_networks,
        )
    )

    simulation_grid["n_steps"] = int(
        settings["n_steps"]
    )

    simulation_grid, batch_grid = (
        generate_batch_grid(
            simulation_grid,
            target_task_minutes=20,
        )
    )

    save_grid(
        batch_grid,
        grids_dir / "batch_grid.csv",
    )

    print(
        f"Total batches: {len(batch_grid)}",
        flush=True,
    )

    print(
        batch_grid[
            ["n_cases", "estimated_runtime_seconds"]
        ].describe(),
        flush=True,
    )

    save_grid(
        simulation_grid,
        grids_dir / "simulation_grid.csv",
    )

    # Preparation summary

    summary = {
        "n_parameter_groups": len(parameter_grid),

        "n_network_combinations": len(network_grid),

        "n_networks": len(network_realizations),

        "n_accepted_networks": int(
            characterized_networks["accepted"].sum()
        ),

        "n_simulation_runs": len(simulation_grid),

        "n_steps": int(settings["n_steps"]),

        "recording_interval": int(
            settings["recording_interval"]
        ),

        "preparation_runtime_seconds": (
            time.perf_counter() - start_time
        ),

        "n_batches": len(batch_grid),

        "estimated_total_cpu_hours": float(
            batch_grid["estimated_runtime_seconds"].sum()/ 3600
        ),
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
        json.dumps(summary, indent=2),
        flush=True,
    )


def estimate_case_runtime(N, R, M, n_steps):
    """Estimate simulation runtime in seconds."""

    reference_steps = 100000

    # Runtime model based on extended pilot results.
    # Conservative extrapolation for untested N, R, M.

    runtime = (
        8.1
        + 0.0075 * N * R
        + 0.00068 * N * R * M
    )

    runtime *= n_steps / reference_steps

    safety_factor = 1.3

    return runtime * safety_factor

def generate_batch_grid(
    simulation_grid,
    target_task_minutes=20,
):

    target_seconds = target_task_minutes * 60

    grid = simulation_grid.copy()

    # Estimate computational cost for each unique
    # combination of computational parameters.

    cost_grid = (
        grid[["N", "R", "M", "n_steps"]]
        .drop_duplicates()
        .copy()
    )

    cost_grid["estimated_runtime_seconds"] = [
        estimate_case_runtime(
            N=row["N"],
            R=row["R"],
            M=row["M"],
            n_steps=row["n_steps"],
        )
        for row in cost_grid.to_dict("records")
    ]

    grid = grid.merge(
        cost_grid,
        on=["N", "R", "M", "n_steps"],
        how="left",
        validate="many_to_one",
    )

    # Group cases sharing the same network.

    grid = grid.sort_values([
        "N",
        "R",
        "network_id",
        "M",
        "parameter_group_id",
        "dynamic_realization_id",
    ]).reset_index(drop=True)

    batch_ids = []
    batch_rows = []

    batch_id = 0
    batch_start = 0
    batch_runtime = 0.0
    batch_n_cases = 0

    runtime_values = (
        grid["estimated_runtime_seconds"]
        .to_numpy()
    )

    for position, runtime in enumerate(runtime_values):

        runtime = float(runtime)

        if (
            batch_n_cases > 0
            and batch_runtime + runtime > target_seconds
        ):

            batch_rows.append({
                "batch_id": batch_id,
                "start_row": batch_start,
                "end_row": position - 1,
                "n_cases": batch_n_cases,
                "estimated_runtime_seconds": batch_runtime,
            })

            batch_id += 1
            batch_start = position
            batch_runtime = 0.0
            batch_n_cases = 0

        batch_ids.append(batch_id)

        batch_runtime += runtime
        batch_n_cases += 1

    if batch_n_cases > 0:

        batch_rows.append({
            "batch_id": batch_id,
            "start_row": batch_start,
            "end_row": len(grid) - 1,
            "n_cases": batch_n_cases,
            "estimated_runtime_seconds": batch_runtime,
        })

    grid["batch_id"] = batch_ids

    batch_grid = pd.DataFrame(batch_rows)

    if int(batch_grid["n_cases"].sum()) != len(grid):

        raise RuntimeError(
            "Batch planning lost simulation cases."
        )

    return grid, batch_grid

# --------------------------------------------------
# Stage 2: Batched stochastic simulations
# --------------------------------------------------


def run_production_batch(
    config,
    batch_id,
):

    output_dir = get_output_dir(config)

    settings = config["production"]

    batch_grid = pd.read_csv(
        output_dir / "grids" / "batch_grid.csv"
    )

    batch_result = batch_grid.loc[
        batch_grid["batch_id"] == batch_id
    ]

    if len(batch_result) != 1:

        raise IndexError(
            f"Invalid batch_id: {batch_id}"
        )

    batch = batch_result.to_dict("records")[0]

    start_row = int(batch["start_row"])
    end_row = int(batch["end_row"])

    if not (0 <= start_row <= end_row):

        raise RuntimeError(
            f"Invalid row range for batch {batch_id}: "
            f"{start_row}-{end_row}"
        )

    batch_cases = pd.read_csv(
        output_dir / "grids" / "simulation_grid.csv",
        skiprows=range(1, start_row + 1),
        nrows=end_row - start_row + 1,
        dtype={
            "network_seed": "uint64",
            "dynamic_seed": "uint64",
        },
    )

    if (
        len(batch_cases) != int(batch["n_cases"])
        or not batch_cases["batch_id"].eq(batch_id).all()
    ):

        raise RuntimeError(
            f"Simulation grid mismatch for batch {batch_id}"
        )

    print(
        f"Batch ID: {batch_id}",
        flush=True,
    )

    print(
        f"Number of cases: {len(batch_cases)}",
        flush=True,
    )

    print(
        f"Estimated runtime: "
        f"{batch['estimated_runtime_seconds']:.2f}s",
        flush=True,
    )

    batch_start = time.perf_counter()

    current_network_id = None
    network = None

    n_completed = 0
    n_skipped = 0

    for case in batch_cases.to_dict("records"):

        combination_id = int(
            case["combination_id"]
        )

        case_dir = get_case_path(
            output_dir,
            combination_id,
        )

        summary_path = case_dir / "summary.json"

        if summary_path.exists():

            print(
                f"Case {combination_id} already completed.",
                flush=True,
            )

            n_skipped += 1
            continue

        network_id = int(case["network_id"])

        # Reuse the loaded network whenever possible.

        if network_id != current_network_id:

            network = load_network(
                get_network_path(
                    output_dir,
                    network_id,
                )
            )

            current_network_id = network_id

        # Validate network identity.

        if network.seed != int(case["network_seed"]):

            raise RuntimeError(
                f"Network seed mismatch for "
                f"case {combination_id}"
            )

        print(
            f"Running case {combination_id}: "
            f"N={case['N']}, "
            f"M={case['M']}, "
            f"R={case['R']}, "
            f"xi={case['xi']}, "
            f"p={case['p']}, "
            f"beta_scaled={case['beta_scaled']}, "
            f"w={case['w']}",
            flush=True,
        )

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

            recording_interval=int(
                settings["recording_interval"]
            ),

            save_state_trajectory=bool(
                settings["save_state_trajectory"]
            ),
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

        n_completed += 1

        print(
            f"Completed case {combination_id}: "
            f"runtime={runtime:.2f}s, "
            f"peak_memory={peak_memory:.2f}MB",
            flush=True,
        )

        del result

    batch_runtime = (
        time.perf_counter() - batch_start
    )

    summary = {

        "batch_id": batch_id,

        "n_cases": len(batch_cases),

        "n_completed": n_completed,

        "n_skipped": n_skipped,

        "batch_runtime_seconds": batch_runtime,

        "batch_peak_memory_mb": get_peak_memory_mb(),
    }

    print(
        json.dumps(summary, indent=2),
        flush=True,
    )

# --------------------------------------------------
# Stage 3: Collect production summaries
# --------------------------------------------------


def collect_production(config):

    output_dir = get_output_dir(config)

    start_time = time.perf_counter()

    grid = read_simulation_grid(output_dir)

    expected_cases = len(grid)

    completed_path = (
        output_dir / "production_summary.csv"
    )

    incomplete_path = (
        output_dir / "incomplete_cases.csv"
    )

    completed_tmp = completed_path.with_suffix(".csv.tmp")
    incomplete_tmp = incomplete_path.with_suffix(".csv.tmp")

    summary_fields = [

        "combination_id",
        "parameter_group_id",
        "batch_id",
        "network_combination_id",
        "network_id",
        "dynamic_realization_id",
        "sweeps",

        "N",
        "M",
        "R",
        "xi",
        "p",
        "beta",
        "beta_scaled",
        "w",

        "network_seed",
        "dynamic_seed",
        "n_steps",

        "initial_global_entropy",
        "initial_mean_institutional_entropy",

        "final_global_entropy",
        "final_mean_institutional_entropy",

        "runtime_seconds",
        "seconds_per_step",
        "peak_memory_mb",

        "status",
    ]

    incomplete_fields = [

        "combination_id",
        "parameter_group_id",
        "batch_id",
        "network_id",
        "reason",
    ]

    n_completed = 0
    n_incomplete = 0

    with (
        open(completed_tmp, "w", newline="") as completed_file,
        open(incomplete_tmp, "w", newline="") as incomplete_file,
    ):

        completed_writer = csv.DictWriter(
            completed_file,
            fieldnames=summary_fields,
        )

        incomplete_writer = csv.DictWriter(
            incomplete_file,
            fieldnames=incomplete_fields,
        )

        completed_writer.writeheader()
        incomplete_writer.writeheader()

        columns = list(grid.columns)

        for position, values in enumerate(
            grid.itertuples(index=False, name=None),
            start=1,
        ):

            case = dict(zip(columns, values))

            combination_id = int(
                case["combination_id"]
            )

            case_dir = get_case_path(
                output_dir,
                combination_id,
            )

            summary_path = case_dir / "summary.json"

            reason = None
            summary = None

            try:

                with open(summary_path) as f:

                    summary = json.load(f)

                if summary["status"] != "completed":

                    reason = "Invalid completion status"

                elif any(
                    int(summary[key]) != int(case[key])
                    for key in (
                        "combination_id",
                        "network_id",
                        "network_seed",
                        "dynamic_seed",
                        "n_steps",
                        "N",
                        "M",
                        "R",
                    )
                ):

                    reason = "Summary metadata mismatch"

                elif any(
                    not math.isclose(
                        float(summary[key]),
                        float(case[key]),
                        rel_tol=1e-12,
                        abs_tol=1e-15,
                    )
                    for key in (
                        "xi",
                        "p",
                        "beta",
                        "beta_scaled",
                        "w",
                    )
                ):

                    reason = "Summary parameter mismatch"

                elif not all(
                    field in summary or field in case
                    for field in summary_fields
                ):

                    reason = "Missing summary fields"

                elif not (
                    case_dir / "trajectory.csv.gz"
                ).is_file():

                    reason = "Missing trajectory file"

                elif not (
                    case_dir / "states.npz"
                ).is_file():

                    reason = "Missing states file"

            except FileNotFoundError:

                reason = "Missing summary.json"

            except (
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                OSError,
            ) as error:

                reason = (
                    f"Invalid summary: {error}"
                )

            if reason is None:

                row = {
                    **case,
                    **summary,
                }

                completed_writer.writerow({

                    field: row[field]

                    for field in summary_fields
                })

                n_completed += 1

            else:

                incomplete_writer.writerow({

                    "combination_id": combination_id,

                    "parameter_group_id": int(
                        case["parameter_group_id"]
                    ),

                    "batch_id": int(
                        case["batch_id"]
                    ),

                    "network_id": int(
                        case["network_id"]
                    ),

                    "reason": reason,
                })

                n_incomplete += 1

            if position % 10000 == 0:

                print(
                    f"Collected {position}/{expected_cases}; "
                    f"completed={n_completed}, "
                    f"incomplete={n_incomplete}",
                    flush=True,
                )

    completed_tmp.replace(completed_path)
    incomplete_tmp.replace(incomplete_path)

    summary = {

        "n_expected_cases": expected_cases,

        "n_completed_cases": n_completed,

        "n_incomplete_cases": n_incomplete,

        "completion_fraction": (
            n_completed / expected_cases
            if expected_cases else 0.0
        ),

        "collection_runtime_seconds": (
            time.perf_counter() - start_time
        ),
    }

    summary_path = (
        output_dir / "collection_summary.json"
    )

    temporary_path = summary_path.with_suffix(".json.tmp")

    with open(temporary_path, "w") as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    temporary_path.replace(summary_path)

    print(
        json.dumps(summary, indent=2),
        flush=True,
    )


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--stage",
        required=True,
        choices=["prepare", "simulate", "collect"]
    )

    parser.add_argument(
        "--batch-id",
        type=int,
    )

    args = parser.parse_args()

    if (
        args.stage == "simulate"
        and args.batch_id is None
    ):

        parser.error(
            "--batch-id is required for simulate stage"
        )

    config = load_config(args.config)

    if args.stage == "prepare":

        prepare_production(config)

    elif args.stage == "simulate":

        run_production_batch(
            config=config,
            batch_id=args.batch_id,
        )

    elif args.stage == "collect":

        collect_production(config)


if __name__ == "__main__":

    main()


"""Analysis of pilot software market simulations."""

import argparse
import json
import re

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from parameter_grid import load_config


# --------------------------------------------------
# Analysis settings
# --------------------------------------------------


FIGURE_FORMAT = "pdf"
DPI = 300

PARAMETER_KEYS = [
    "N",
    "M",
    "R",
    "xi",
    "p",
    "beta_scaled",
    "w",
]

RUNTIME_PARAMETERS = PARAMETER_KEYS.copy()

TOPOLOGY_METRICS = [
    "directed_clustering_coefficient",
    "mean_directed_path_length",
    "directed_global_efficiency",
    "reachable_pair_fraction",
    "largest_scc_fraction",
    "relative_clustering",
    "relative_path_length",
]

ENSEMBLE_PERCENTILES = [
    5,
    25,
    50,
    75,
    95,
]


# --------------------------------------------------
# Input and output
# --------------------------------------------------


def get_directories(config):

    pilot_dir = (
        Path(config["project"]["output_dir"])
        / "pilot"
    )

    analysis_dir = pilot_dir / "analysis"

    directories = {
        "root": analysis_dir,
        "topology": analysis_dir / "topology",
        "dynamics": analysis_dir / "dynamics",
        "resources": analysis_dir / "resources",
        "diagnostics": analysis_dir / "diagnostics",
    }

    for path in directories.values():

        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    return pilot_dir, directories


def load_pilot_data(pilot_dir):

    networks = pd.read_csv(
        pilot_dir / "grids" / "network_grid.csv",
        dtype={
            "network_seed": "uint64",
        },
    )

    grid = pd.read_csv(
        pilot_dir / "grids" / "simulation_grid.csv",
        dtype={
            "network_seed": "uint64",
            "dynamic_seed": "uint64",
        },
    )

    summary = pd.read_csv(
        pilot_dir / "pilot_summary.csv",
        dtype={
            "network_seed": "uint64",
            "dynamic_seed": "uint64",
        },
    )

    return networks, grid, summary


def save_figure(fig, output_dir, name):

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{name}.{FIGURE_FORMAT}",
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


def load_trajectory(pilot_dir, combination_id):

    path = (
        pilot_dir
        / "simulations"
        / f"case_{int(combination_id):08d}"
        / "trajectory.csv.gz"
    )

    return pd.read_csv(path)


def get_share_columns(trajectory):
    """Return software share columns in numerical order."""

    columns = [
        column
        for column in trajectory.columns
        if re.fullmatch(
            r"software_\d+_share",
            column,
        )
    ]

    return sorted(
        columns,
        key=lambda column: int(
            column.split("_")[1]
        ),
    )


# --------------------------------------------------
# 1. Topology analysis
# --------------------------------------------------


def analyze_topology(networks, output_dir):

    available_metrics = [
        metric
        for metric in TOPOLOGY_METRICS
        if metric in networks.columns
    ]

    grouped = networks.groupby(
        ["N", "R", "xi"],
        dropna=False,
    )

    topology_summary = grouped[
        available_metrics
    ].agg([
        "count",
        "mean",
        "std",
        "median",
        "min",
        "max",
    ])

    topology_summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in topology_summary.columns
    ]

    topology_summary.reset_index().to_csv(
        output_dir / "topology_summary.csv",
        index=False,
    )

    # Filtering statistics

    if "accepted" in networks.columns:

        filtering_summary = grouped[
            "accepted"
        ].agg([
            "count",
            "sum",
            "mean",
        ])

        filtering_summary.columns = [
            "n_networks",
            "n_accepted",
            "acceptance_fraction",
        ]

        filtering_summary.reset_index().to_csv(
            output_dir / "filtering_summary.csv",
            index=False,
        )

    # Topology metrics versus rewiring probability

    for metric in available_metrics:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        for (N, R), subset in networks.groupby(
            ["N", "R"]
        ):

            stats = (
                subset.groupby("xi")[metric]
                .agg(["mean", "std"])
                .sort_index()
            )

            ax.errorbar(
                stats.index,
                stats["mean"],
                yerr=stats["std"].fillna(0),
                marker="o",
                capsize=3,
                label=f"N={N}, R={R}",
            )

        ax.set_xscale(
            "symlog",
            linthresh=0.001,
        )

        ax.set_xlabel(
            "Rewiring probability"
        )

        ax.set_ylabel(
            metric.replace("_", " ")
        )

        ax.legend()

        save_figure(
            fig,
            output_dir,
            metric,
        )

    plot_small_world_characterization(
        networks,
        output_dir,
    )


def plot_small_world_characterization(
    networks,
    output_dir,
):

    required = {
        "relative_clustering",
        "relative_path_length",
    }

    if not required.issubset(networks.columns):
        return

    for (N, R), subset in networks.groupby(
        ["N", "R"]
    ):

        valid = subset.dropna(
            subset=list(required)
        )

        if valid.empty:
            continue

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        scatter = ax.scatter(
            valid["relative_path_length"],
            valid["relative_clustering"],
            c=valid["xi"],
            cmap="viridis",
            alpha=0.8,
        )

        ax.axhline(
            1.0,
            linestyle="--",
            color="gray",
        )

        ax.axvline(
            1.0,
            linestyle="--",
            color="gray",
        )

        ax.set_xlabel(
            "Relative directed path length"
        )

        ax.set_ylabel(
            "Relative clustering coefficient"
        )

        ax.set_title(
            f"N={N}, R={R}"
        )

        fig.colorbar(
            scatter,
            ax=ax,
            label="Rewiring probability",
        )

        save_figure(
            fig,
            output_dir,
            f"small_world_N{N}_R{R}",
        )


# --------------------------------------------------
# 2. Trajectory validation
# --------------------------------------------------


def validate_trajectory(
    trajectory,
    expected_M=None,
    expected_n_steps=None,
    tolerance=1e-8,
):

    reasons = []

    required = {
        "step",
        "global_entropy",
        "mean_institutional_entropy",
    }

    if not required.issubset(
        trajectory.columns
    ):

        return [
            "Missing required trajectory columns"
        ]

    if trajectory.empty:
        return ["Empty trajectory"]

    HG = trajectory[
        "global_entropy"
    ].to_numpy()

    HI = trajectory[
        "mean_institutional_entropy"
    ].to_numpy()

    if not np.all(np.isfinite(HG)):

        reasons.append(
            "Non-finite global entropy"
        )

    if not np.all(np.isfinite(HI)):

        reasons.append(
            "Non-finite mean institutional entropy"
        )

    if np.any(HG < -tolerance):

        reasons.append(
            "Negative global entropy"
        )

    if np.any(HG > 1.0 + tolerance):

        reasons.append(
            "Global entropy exceeds one"
        )

    if np.any(HI < -tolerance):

        reasons.append(
            "Negative mean institutional entropy"
        )

    if np.any(HI > 1.0 + tolerance):

        reasons.append(
            "Mean institutional entropy exceeds one"
        )

    if np.any(HI > HG + tolerance):

        reasons.append(
            "H_I exceeds H_G"
        )

    share_columns = get_share_columns(
        trajectory
    )

    if not share_columns:

        reasons.append(
            "Missing software share columns"
        )

    else:

        if expected_M is not None:

            expected_columns = [
                f"software_{k + 1}_share"
                for k in range(expected_M)
            ]

            if share_columns != expected_columns:

                reasons.append(
                    "Software share columns do not "
                    "match expected M"
                )

        shares = trajectory[
            share_columns
        ].to_numpy()

        if not np.all(np.isfinite(shares)):

            reasons.append(
                "Non-finite software shares"
            )

        if np.any(shares < -tolerance):

            reasons.append(
                "Negative software share"
            )

        if np.any(shares > 1.0 + tolerance):

            reasons.append(
                "Software share exceeds one"
            )

        if not np.allclose(
            shares.sum(axis=1),
            1.0,
            atol=tolerance,
            rtol=0,
        ):

            reasons.append(
                "Global software shares do not sum to one"
            )

    steps = trajectory["step"].to_numpy()

    if not np.all(np.isfinite(steps)):

        reasons.append(
            "Non-finite time steps"
        )

    if steps[0] != 0:

        reasons.append(
            "Initial time step is missing"
        )

    if np.any(np.diff(steps) <= 0):

        reasons.append(
            "Time steps are not strictly increasing"
        )

    if expected_n_steps is not None:

        if steps[-1] != expected_n_steps:

            reasons.append(
                "Final time step is missing"
            )

    return reasons


def summarize_trajectory(trajectory):

    HG = trajectory[
        "global_entropy"
    ].to_numpy()

    HI = trajectory[
        "mean_institutional_entropy"
    ].to_numpy()

    share_columns = get_share_columns(
        trajectory
    )

    shares = trajectory[
        share_columns
    ].to_numpy()

    dominant_software = np.argmax(
        shares,
        axis=1,
    )

    return {

        "n_records": len(trajectory),

        "HG_initial": float(HG[0]),
        "HG_final": float(HG[-1]),
        "HG_min": float(HG.min()),
        "HG_max": float(HG.max()),

        "HI_initial": float(HI[0]),
        "HI_final": float(HI[-1]),
        "HI_min": float(HI.min()),
        "HI_max": float(HI.max()),

        "final_largest_software_share": float(
            shares[-1].max()
        ),

        "final_dominant_software": int(
            dominant_software[-1] + 1
        ),

        "dominant_software_switches": int(
            np.count_nonzero(
                np.diff(dominant_software)
            )
        ),
    }


# --------------------------------------------------
# 3. Individual trajectory plots
# --------------------------------------------------


def select_plot_cases(summary, seed=42):
    """
    Randomly select one valid realization
    per complete parameter combination.

    Selection does not depend on simulation outcomes.
    """

    rng = np.random.default_rng(seed)

    selected_cases = set()

    for _, subset in summary.groupby(
        PARAMETER_KEYS,
        sort=True,
    ):

        case_ids = np.sort(
            subset["combination_id"]
            .astype(int)
            .to_numpy()
        )

        selected_cases.add(
            int(rng.choice(case_ids))
        )

    return selected_cases


def plot_trajectory(
    trajectory,
    case,
    output_dir,
):

    combination_id = int(
        case["combination_id"]
    )

    share_columns = get_share_columns(
        trajectory
    )

    title = (
        f"Case {combination_id}: "
        f"N={int(case['N'])}, "
        f"M={int(case['M'])}, "
        f"R={int(case['R'])}, "
        f"xi={case['xi']:g}\n"
        f"p={case['p']:g}, "
        f"beta_scaled={case['beta_scaled']:g}, "
        f"w={case['w']:g}"
    )

    # Entropy trajectory

    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    ax.plot(
        trajectory["step"],
        trajectory["global_entropy"],
        label="Global entropy",
    )

    ax.plot(
        trajectory["step"],
        trajectory["mean_institutional_entropy"],
        label="Mean institutional entropy",
    )

    ax.set_xlabel("Time step")
    ax.set_ylabel("Normalized entropy")

    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend()

    save_figure(
        fig,
        output_dir,
        f"entropy_case_{combination_id:08d}",
    )

    # Global software share trajectory

    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    ax.stackplot(
        trajectory["step"].to_numpy(),
        trajectory[share_columns].to_numpy().T,
        labels=[
            f"Software {k + 1}"
            for k in range(len(share_columns))
        ],
    )

    ax.set_xlabel("Time step")
    ax.set_ylabel("Global software share")

    ax.set_ylim(0, 1)
    ax.set_title(title)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )

    save_figure(
        fig,
        output_dir,
        f"shares_case_{combination_id:08d}",
    )


# --------------------------------------------------
# 4. Ensemble trajectory analysis
# --------------------------------------------------


def plot_ensemble_trajectories(
    pilot_dir,
    summary,
    output_dir,
):
    """
    Calculate pointwise ensemble statistics across
    all valid realizations of each parameter combination.

    Percentile bands describe realization variability,
    not confidence intervals.

    No temporal averaging is applied.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensemble_index = []

    grouped = summary.groupby(
        PARAMETER_KEYS,
        sort=True,
    )

    n_groups = grouped.ngroups

    for group_id, (parameters, subset) in enumerate(
        grouped
    ):

        parameter_dict = dict(
            zip(
                PARAMETER_KEYS,
                parameters,
            )
        )

        HG_all = []
        HI_all = []

        reference_steps = None

        for combination_id in subset[
            "combination_id"
        ]:

            trajectory = load_trajectory(
                pilot_dir,
                combination_id,
            )

            steps = trajectory[
                "step"
            ].to_numpy()

            if reference_steps is None:

                reference_steps = steps

            elif not np.array_equal(
                reference_steps,
                steps,
            ):

                raise ValueError(
                    "Inconsistent recorded steps in "
                    f"ensemble group {group_id}, "
                    f"case {combination_id}."
                )

            HG_all.append(
                trajectory[
                    "global_entropy"
                ].to_numpy()
            )

            HI_all.append(
                trajectory[
                    "mean_institutional_entropy"
                ].to_numpy()
            )

        HG_all = np.stack(
            HG_all,
            axis=0,
        )

        HI_all = np.stack(
            HI_all,
            axis=0,
        )

        HG_quantiles = np.percentile(
            HG_all,
            ENSEMBLE_PERCENTILES,
            axis=0,
        )

        HI_quantiles = np.percentile(
            HI_all,
            ENSEMBLE_PERCENTILES,
            axis=0,
        )

        statistics = pd.DataFrame({

            "step": reference_steps,

            "n_realizations": len(HG_all),
        })

        for idx, q in enumerate(
            ENSEMBLE_PERCENTILES
        ):

            statistics[f"HG_p{q:02d}"] = (
                HG_quantiles[idx]
            )

            statistics[f"HI_p{q:02d}"] = (
                HI_quantiles[idx]
            )

        filename = (
            f"ensemble_{group_id:05d}"
        )

        statistics.to_csv(

            output_dir / f"{filename}.csv.gz",

            index=False,

            compression="gzip",
        )

        # Plot pointwise median and percentile bands.

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        entropy_series = [

            (
                HG_quantiles,
                "tab:blue",
                "Global entropy",
            ),

            (
                HI_quantiles,
                "tab:orange",
                "Mean institutional entropy",
            ),
        ]

        for quantiles, color, label in (
            entropy_series
        ):

            # 5th–95th percentile band

            ax.fill_between(
                reference_steps,
                quantiles[0],
                quantiles[4],
                color=color,
                alpha=0.12,
            )

            # 25th–75th percentile band

            ax.fill_between(
                reference_steps,
                quantiles[1],
                quantiles[3],
                color=color,
                alpha=0.25,
            )

            # Median

            ax.plot(
                reference_steps,
                quantiles[2],
                color=color,
                linewidth=1.5,
                label=label,
            )

        n_networks = subset[
            "network_id"
        ].nunique()

        title = (
            f"N={int(parameter_dict['N'])}, "
            f"M={int(parameter_dict['M'])}, "
            f"R={int(parameter_dict['R'])}, "
            f"xi={parameter_dict['xi']:g}\n"
            f"p={parameter_dict['p']:g}, "
            f"beta_scaled={parameter_dict['beta_scaled']:g}, "
            f"w={parameter_dict['w']:g}\n"
            f"{len(HG_all)} realizations, "
            f"{n_networks} networks"
        )

        ax.set_title(title)

        ax.set_xlabel("Time step")
        ax.set_ylabel("Normalized entropy")

        ax.set_ylim(-0.02, 1.02)

        ax.legend()

        ax.text(
            0.01,
            0.02,
            "Bands: 25–75% and 5–95%",
            transform=ax.transAxes,
            fontsize=8,
        )

        save_figure(
            fig,
            output_dir,
            filename,
        )

        ensemble_index.append({

            "ensemble_id": group_id,

            **parameter_dict,

            "n_realizations": len(HG_all),

            "n_network_realizations": n_networks,

            "trajectory_file": (
                f"{filename}.csv.gz"
            ),

            "figure_file": (
                f"{filename}.{FIGURE_FORMAT}"
            ),
        })

        if (
            (group_id + 1) % 20 == 0
            or group_id + 1 == n_groups
        ):

            print(
                f"Ensemble groups: "
                f"{group_id + 1}/{n_groups}",
                flush=True,
            )

    pd.DataFrame(
        ensemble_index
    ).to_csv(

        output_dir / "ensemble_index.csv",

        index=False,
    )


# --------------------------------------------------
# 5. Aggregate dynamics analysis
# --------------------------------------------------


def plot_entropy_outcomes(
    summary,
    output_dir,
):

    for M, subset in summary.groupby("M"):

        fig, ax = plt.subplots(
            figsize=(6, 6)
        )

        scatter = ax.scatter(
            subset["HG_final"],
            subset["HI_final"],
            c=subset["beta_scaled"],
            cmap="viridis",
            alpha=0.5,
            s=18,
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
        )

        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)

        ax.set_xlabel(
            "Final normalized global entropy"
        )

        ax.set_ylabel(
            "Final normalized mean institutional entropy"
        )

        ax.set_title(f"M={M}")

        fig.colorbar(
            scatter,
            ax=ax,
            label="Scaled beta",
        )

        save_figure(
            fig,
            output_dir,
            f"entropy_outcomes_M{M}",
        )


def summarize_parameter_outcomes(
    summary,
    output_dir,
):

    grouped = summary.groupby(
        PARAMETER_KEYS
    )

    statistics = grouped[
        [
            "HG_final",
            "HI_final",
            "final_largest_software_share",
        ]
    ].agg([
        "count",
        "mean",
        "std",
        "median",
        "min",
        "max",
    ])

    statistics.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in statistics.columns
    ]

    statistics.reset_index().to_csv(

        output_dir / "parameter_outcomes.csv",

        index=False,
    )


def analyze_dynamics(
    pilot_dir,
    summary,
    output_dir,
    selection_seed=42,
):

    rows = []
    invalid = []

    trajectory_dir = (
        output_dir / "trajectories"
    )

    trajectory_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Validate and summarize every completed realization.

    total_cases = len(summary)

    for index, case in enumerate(
        summary.to_dict("records"),
        start=1,
    ):

        combination_id = int(
            case["combination_id"]
        )

        try:

            trajectory = load_trajectory(
                pilot_dir,
                combination_id,
            )

            reasons = validate_trajectory(

                trajectory,

                expected_M=int(
                    case["M"]
                ),

                expected_n_steps=int(
                    case["n_steps"]
                ),
            )

            if reasons:

                invalid.append({

                    "combination_id": combination_id,

                    "reason": "; ".join(
                        reasons
                    ),
                })

            else:

                statistics = summarize_trajectory(
                    trajectory
                )

                rows.append({

                    **case,

                    **statistics,
                })

        except Exception as error:

            invalid.append({

                "combination_id": combination_id,

                "reason": str(error),
            })

        if (
            index % 100 == 0
            or index == total_cases
        ):

            print(
                f"Validated trajectories: "
                f"{index}/{total_cases}",
                flush=True,
            )

    dynamics_summary = pd.DataFrame(rows)

    dynamics_summary.to_csv(

        output_dir / "dynamics_summary.csv",

        index=False,
    )

    pd.DataFrame(

        invalid,

        columns=[
            "combination_id",
            "reason",
        ],

    ).to_csv(

        output_dir / "invalid_trajectories.csv",

        index=False,
    )

    if dynamics_summary.empty:
        return dynamics_summary

    # Select one valid realization per parameter group.

    selected_cases = select_plot_cases(

        dynamics_summary,

        seed=selection_seed,
    )

    selected_summary = dynamics_summary.loc[

        dynamics_summary[
            "combination_id"
        ].isin(selected_cases)

    ].copy()

    selected_summary = selected_summary.sort_values(
        PARAMETER_KEYS
    )

    selected_summary.to_csv(

        trajectory_dir / "selected_cases.csv",

        index=False,
    )

    # Plot individual trajectories.

    n_selected = len(selected_summary)

    for index, case in enumerate(
        selected_summary.to_dict("records"),
        start=1,
    ):

        trajectory = load_trajectory(

            pilot_dir,

            case["combination_id"],
        )

        plot_trajectory(

            trajectory,

            case,

            trajectory_dir,
        )

        if (
            index % 20 == 0
            or index == n_selected
        ):

            print(
                f"Individual trajectory plots: "
                f"{index}/{n_selected}",
                flush=True,
            )

    # Calculate ensemble statistics from all valid cases.

    plot_ensemble_trajectories(

        pilot_dir,

        dynamics_summary,

        output_dir / "ensembles",
    )

    plot_entropy_outcomes(

        dynamics_summary,

        output_dir,
    )

    summarize_parameter_outcomes(

        dynamics_summary,

        output_dir,
    )

    return dynamics_summary


# --------------------------------------------------
# 6. Computational resource analysis
# --------------------------------------------------


def analyze_resources(
    summary,
    output_dir,
    target_task_minutes=20,
):

    metrics = [
        "runtime_seconds",
        "seconds_per_step",
        "peak_memory_mb",
    ]

    summary[metrics].describe(

        percentiles=[
            0.5,
            0.9,
            0.95,
            0.99,
        ],

    ).to_csv(

        output_dir / "resource_summary.csv"
    )

    for parameter in RUNTIME_PARAMETERS:

        stats = (

            summary.groupby(parameter)[metrics]

            .agg([
                "count",
                "mean",
                "std",
                "median",
                "min",
                "max",
            ])
        )

        stats.columns = [
            f"{metric}_{statistic}"
            for metric, statistic
            in stats.columns
        ]

        stats.reset_index().to_csv(

            output_dir / f"resources_by_{parameter}.csv",

            index=False,
        )

        for metric in metrics:

            fig, ax = plt.subplots(
                figsize=(7, 4)
            )

            labels = []
            values = []

            for value, subset in summary.groupby(
                parameter
            ):

                observations = subset[
                    metric
                ].to_numpy()

                observations = observations[
                    np.isfinite(observations)
                ]

                if len(observations) == 0:
                    continue

                labels.append(str(value))

                values.append(observations)

            if not values:

                plt.close(fig)

                continue

            ax.boxplot(values)

            ax.set_xticks(

                np.arange(
                    1,
                    len(labels) + 1,
                ),

                labels,
            )

            ax.set_xlabel(parameter)

            ax.set_ylabel(
                metric.replace("_", " ")
            )

            save_figure(

                fig,

                output_dir,

                f"{metric}_by_{parameter}",
            )

    estimate_batch_sizes(

        summary,

        output_dir,

        target_task_minutes,
    )


def estimate_batch_sizes(
    summary,
    output_dir,
    target_task_minutes,
):
    """
    Estimate the number of sequential simulation cases
    per CPU task using observed simulation runtime.

    Estimates apply to the current pilot duration.
    Scheduler and I/O overhead are not included.
    """

    if target_task_minutes <= 0:

        raise ValueError(
            "Target task duration must be positive."
        )

    target_seconds = (
        target_task_minutes * 60
    )

    rows = []

    group_keys = [
        "N",
        "R",
        "M",
        "n_steps",
    ]

    for parameters, subset in summary.groupby(
        group_keys
    ):

        N, R, M, n_steps = parameters

        runtime = subset[
            "runtime_seconds"
        ].to_numpy()

        runtime = runtime[

            np.isfinite(runtime)
            & (runtime > 0)
        ]

        if len(runtime) == 0:
            continue

        median_runtime = float(
            np.median(runtime)
        )

        p95_runtime = float(
            np.quantile(
                runtime,
                0.95,
            )
        )

        rows.append({

            "N": N,

            "R": R,

            "M": M,

            "n_steps": n_steps,

            "n_observations": len(runtime),

            "median_runtime_seconds": (
                median_runtime
            ),

            "p95_runtime_seconds": (
                p95_runtime
            ),

            "peak_memory_p95_mb": float(

                subset[
                    "peak_memory_mb"
                ].quantile(0.95)
            ),

            "target_task_minutes": (
                target_task_minutes
            ),

            "cases_per_task_median_estimate": max(

                1,

                int(
                    target_seconds
                    / median_runtime
                ),
            ),

            "cases_per_task_p95_estimate": max(

                1,

                int(
                    target_seconds
                    / p95_runtime
                ),
            ),
        })

    pd.DataFrame(rows).to_csv(

        output_dir / "batch_size_estimates.csv",

        index=False,
    )


# --------------------------------------------------
# 7. Slurm log diagnostics
# --------------------------------------------------


COMBINATION_PATTERN = re.compile(
    r"Combination ID:\s*(\d+)"
)

COMPLETION_PATTERN = re.compile(
    r"Completed case\s+(\d+):\s*"
    r"runtime=([\d.]+)s,\s*"
    r"peak_memory=([\d.]+)MB"
)

ERROR_PATTERN = re.compile(
    r"Traceback|"
    r"ModuleNotFoundError|"
    r"MemoryError|"
    r"OutOfMemory|"
    r"oom.kill|"
    r"TIME LIMIT|"
    r"CANCELLED|"
    r"Segmentation fault|"
    r"RuntimeError|"
    r"ValueError|"
    r"IndexError|"
    r"FileNotFoundError|"
    r"\bKilled\b",
    re.IGNORECASE,
)

LOG_FILENAME_PATTERN = re.compile(
    r"pilot_(\d+)_(\d+)\.(out|err)$"
)


def analyze_slurm_logs(
    log_dir,
    grid,
    summary,
    output_dir,
):

    log_dir = Path(log_dir)

    submitted_jobs = {}

    submission_log = (

        output_dir.parent.parent

        / "submitted_jobs.tsv"
    )

    if submission_log.exists():

        submissions = pd.read_csv(

            submission_log,

            sep="\t",

            dtype={
                "job_id": str,
            },
        )

        for row in submissions.to_dict("records"):

            job_id = row[
                "job_id"
            ].split(";")[0]

            submitted_jobs[job_id] = int(
                row["offset"]
            )

    valid_ids = set(

        grid[
            "combination_id"
        ].astype(int)
    )

    completed_ids = set(

        summary[
            "combination_id"
        ].astype(int)
    )

    rows = []
    error_rows = []

    # Group stdout and stderr by array task.

    log_groups = {}

    for path in log_dir.glob("pilot_*"):

        match = LOG_FILENAME_PATTERN.match(
            path.name
        )

        if match is None:
            continue

        job_id, task_id, extension = (
            match.groups()
        )

        key = (
            job_id,
            int(task_id),
        )

        log_groups.setdefault(

            key,

            {},

        )[extension] = path

    for (job_id, task_id), paths in sorted(
        log_groups.items()
    ):

        stdout = ""
        stderr = ""

        if "out" in paths:

            stdout = paths[
                "out"
            ].read_text(
                errors="replace"
            )

        if "err" in paths:

            stderr = paths[
                "err"
            ].read_text(
                errors="replace"
            )

        combination_match = (
            COMBINATION_PATTERN.search(
                stdout
            )
        )

        completion = COMPLETION_PATTERN.search(
            stdout
        )

        if combination_match:

            combination_id = int(
                combination_match.group(1)
            )

        elif completion:

            combination_id = int(
                completion.group(1)
            )

        elif job_id in submitted_jobs:

            combination_id = (

                submitted_jobs[job_id]

                + task_id
            )

        else:

            combination_id = None

        error_lines = [

            line.strip()

            for line in (

                stdout + "\n" + stderr

            ).splitlines()

            if ERROR_PATTERN.search(line)
        ]

        rows.append({

            "job_id": job_id,

            "array_task_id": task_id,

            "combination_id": combination_id,

            "valid_combination_id": (
                combination_id in valid_ids
            ),

            "completion_in_stdout": (
                completion is not None
            ),

            "completion_in_summary": (
                combination_id in completed_ids
            ),

            "runtime_from_stdout": (

                float(completion.group(2))

                if completion else np.nan
            ),

            "peak_memory_from_stdout": (

                float(completion.group(3))

                if completion else np.nan
            ),

            "stdout_exists": (
                "out" in paths
            ),

            "stderr_exists": (
                "err" in paths
            ),

            "stderr_nonempty": bool(
                stderr.strip()
            ),

            "error_pattern_detected": bool(
                error_lines
            ),
        })

        for line in error_lines:

            error_rows.append({

                "job_id": job_id,

                "array_task_id": task_id,

                "combination_id": combination_id,

                "message": line,
            })

    diagnostic_columns = [
        "job_id",
        "array_task_id",
        "combination_id",
        "valid_combination_id",
        "completion_in_stdout",
        "completion_in_summary",
        "runtime_from_stdout",
        "peak_memory_from_stdout",
        "stdout_exists",
        "stderr_exists",
        "stderr_nonempty",
        "error_pattern_detected",
    ]

    diagnostics = pd.DataFrame(

        rows,

        columns=diagnostic_columns,
    )

    diagnostics.to_csv(

        output_dir / "slurm_log_diagnostics.csv",

        index=False,
    )

    pd.DataFrame(

        error_rows,

        columns=[
            "job_id",
            "array_task_id",
            "combination_id",
            "message",
        ],

    ).to_csv(

        output_dir / "slurm_errors.csv",

        index=False,
    )

    incomplete_ids = sorted(

        valid_ids - completed_ids
    )

    pd.DataFrame({

        "combination_id": incomplete_ids,

    }).to_csv(

        output_dir / "incomplete_cases.csv",

        index=False,
    )

    return {

        "n_log_groups": len(log_groups),

        "n_error_messages": len(error_rows),

        "n_expected_cases": len(valid_ids),

        "n_completed_cases": len(

            valid_ids & completed_ids
        ),

        "n_incomplete_cases": len(
            incomplete_ids
        ),
    }


# --------------------------------------------------
# 8. Main analysis
# --------------------------------------------------


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--config",

        default="config.yaml",
    )

    parser.add_argument(

        "--log-dir",

        default="logs",
    )

    parser.add_argument(

        "--selection-seed",

        type=int,

        default=None,
    )

    parser.add_argument(

        "--target-task-minutes",

        type=float,

        default=20,
    )

    args = parser.parse_args()

    if args.target_task_minutes <= 0:

        parser.error(
            "--target-task-minutes must be positive."
        )

    config = load_config(
        args.config
    )

    selection_seed = (

        args.selection_seed

        if args.selection_seed is not None

        else config["project"]["random_seed"]
    )

    pilot_dir, directories = get_directories(
        config
    )

    networks, grid, summary = load_pilot_data(
        pilot_dir
    )

    if summary.empty:

        raise ValueError(
            "No completed pilot cases available."
        )

    # Analyze network topology.

    print(
        "Analyzing network topology...",
        flush=True,
    )

    analyze_topology(

        networks,

        directories["topology"],
    )

    # Analyze individual and ensemble trajectories.

    print(
        "Analyzing dynamics...",
        flush=True,
    )

    dynamics_summary = analyze_dynamics(

        pilot_dir,

        summary,

        directories["dynamics"],

        selection_seed=selection_seed,
    )

    # Analyze computational resources.

    print(
        "Analyzing computational resources...",
        flush=True,
    )

    analyze_resources(

        summary,

        directories["resources"],

        target_task_minutes=(
            args.target_task_minutes
        ),
    )

    # Analyze Slurm logs.

    print(
        "Analyzing Slurm logs...",
        flush=True,
    )

    job_summary = analyze_slurm_logs(

        args.log_dir,

        grid,

        summary,

        directories["diagnostics"],
    )

    if dynamics_summary.empty:

        n_parameter_groups = 0

    else:

        n_parameter_groups = (

            dynamics_summary.groupby(

                PARAMETER_KEYS

            ).ngroups
        )

    analysis_summary = {

        **job_summary,

        "n_networks": len(networks),

        "n_valid_trajectories": len(
            dynamics_summary
        ),

        "n_invalid_trajectories": (

            len(summary)

            - len(dynamics_summary)
        ),

        "n_parameter_groups": n_parameter_groups,

        "n_selected_individual_realizations": (
            n_parameter_groups
        ),

        "n_ensemble_trajectories": (
            n_parameter_groups
        ),

        "selection_seed": int(
            selection_seed
        ),

        "ensemble_percentiles": (
            ENSEMBLE_PERCENTILES
        ),

        "median_runtime_seconds": float(

            summary[
                "runtime_seconds"
            ].median()
        ),

        "p95_runtime_seconds": float(

            summary[
                "runtime_seconds"
            ].quantile(0.95)
        ),

        "maximum_peak_memory_mb": float(

            summary[
                "peak_memory_mb"
            ].max()
        ),
    }

    with open(

        directories["root"]
        / "analysis_summary.json",

        "w",

    ) as f:

        json.dump(

            analysis_summary,

            f,

            indent=2,
        )

    print(

        json.dumps(
            analysis_summary,
            indent=2,
        ),

        flush=True,
    )


if __name__ == "__main__":
    main()


import json

from parameter_grid import load_config, save_grid

from run import (
    get_output_dir,
    generate_batch_grid,
    read_simulation_grid,
)


def main():

    config = load_config("config.yaml")

    output_dir = get_output_dir(config)
    grids_dir = output_dir / "grids"

    simulation_grid = read_simulation_grid(output_dir)

    # Remove previous batch planning information.

    simulation_grid = simulation_grid.drop(
        columns=[
            "batch_id",
            "estimated_runtime_seconds",
        ]
    )

    # Rebatch with a target runtime of 24 hours.

    simulation_grid, batch_grid = generate_batch_grid(
        simulation_grid,
        target_task_minutes=1440,
    )

    save_grid(
        simulation_grid,
        grids_dir / "simulation_grid.csv",
    )

    save_grid(
        batch_grid,
        grids_dir / "batch_grid.csv",
    )

    summary_path = (
        output_dir / "preparation_summary.json"
    )

    with open(summary_path) as f:
        summary = json.load(f)

    summary["n_batches"] = len(batch_grid)

    summary["target_batch_minutes"] = 1440

    summary["estimated_total_cpu_hours"] = float(
        batch_grid["estimated_runtime_seconds"].sum()
        / 3600
    )

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    print(
        batch_grid[
            ["n_cases", "estimated_runtime_seconds"]
        ].describe()
    )


if __name__ == "__main__":
    main()

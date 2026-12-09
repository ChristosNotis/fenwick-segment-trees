"""
Performance visualization for data structure benchmarks.

Reads benchmark CSV files and generates publication-ready
charts for construction, range queries, point updates,
and relative query speedup.
"""

import argparse
import csv

from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


@dataclass(frozen=True, slots=True)
class PlotResult:
    """
    Store the measurements required for visualization.

    Execution times are expressed in milliseconds to
    improve readability without changing the raw CSV data.
    """

    structure: str
    build_ms: float
    query_ms: float
    update_ms: float


def load_results(
    csv_path: Path
) -> tuple[list[PlotResult], str]:
    """
    Load measurements from a single benchmark experiment.

    Convert nanoseconds to milliseconds and verify that
    all rows belong to the same experiment.

    Returns:
        A list of plot results and an experiment subtitle.

    Raises:
        ValueError: If the CSV is empty, inconsistent,
            or missing the required baseline.

    Time complexity: O(m).
    Space complexity: O(m).

    Here, m is the number of CSV records.
    """
    with csv_path.open(
        newline="",
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("CSV contains no benchmark results")

    metadata_fields = (
        "timestamp_utc",
        "dataset_size",
        "dataset_seed",
        "workload_seed",
        "distribution",
        "num_queries",
        "num_updates"
    )

    first = rows[0]

    results: list[PlotResult] = []
    structures: set[str] = set()

    for row in rows:

        # Avoid comparing measurements collected under
        # different experimental configurations.
        if any(
            row[field] != first[field]
            for field in metadata_fields
        ):
            raise ValueError(
                "CSV contains different experiments"
            )

        name = row["structure"]

        # A single experiment must contain only one
        # measurement record for each implementation.
        if name in structures:
            raise ValueError("Duplicate data structure")

        structures.add(name)

        build_ns = int(row["build_ns"])
        query_ns = int(row["query_ns"])
        update_ns = int(row["update_ns"])

        if min(build_ns, query_ns, update_ns) < 0:
            raise ValueError("Negative execution time")

        # Speedup requires a positive query duration.
        if query_ns == 0:
            raise ValueError("Query time must be positive")

        results.append(
            PlotResult(
                structure=name,
                build_ms=build_ns / 1_000_000,
                query_ms=query_ns / 1_000_000,
                update_ms=update_ns / 1_000_000
            )
        )

    if "Naive" not in structures:
        raise ValueError("Missing Naive baseline")

    if int(first["num_queries"]) <= 0:
        raise ValueError("Experiment contains no queries")

    subtitle = (
        f"n = {int(first['dataset_size']):,} | "
        f"Queries = {int(first['num_queries']):,} | "
        f"Updates = {int(first['num_updates']):,}"
    )

    return results, subtitle


def _create_bar_chart(
    names: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    subtitle: str,
    output_path: Path,
    logarithmic: bool = False
) -> None:
    """
    Generate and save a single bar chart.

    Uses a non-interactive rendering backend so charts
    can be generated without opening graphical windows.

    Logarithmic scaling is used only when every measured
    value is strictly positive.
    """

    # Create an independent figure without relying on
    # Matplotlib's global pyplot state.
    fig = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(fig)

    ax = fig.subplots()

    bars = ax.bar(names, values)

    fig.suptitle(title, fontsize=16, fontweight="bold")
    ax.set_title(subtitle, fontsize=10)

    ax.set_xlabel("Data Structure")
    ax.set_ylabel(ylabel)

    # Use logarithmic scaling when comparing execution
    # times that differ by several orders of magnitude.
    if logarithmic and all(value > 0 for value in values):
        ax.set_yscale("log")

        ax.set_ylim(
            bottom=min(values) / 2,
            top=max(values) * 3
        )

    else:
        ax.set_ylim(
            bottom=0,
            top=max(max(values) * 1.3, 0.001)
        )

    # Display the original values above the bars,
    # regardless of the selected axis scale.
    ax.bar_label(
        bars,
        labels=[f"{value:,.3f}" for value in values],
        padding=5,
        fontsize=10
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    # Save a high-resolution image suitable for reports.
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.clear()


def create_plots(
    csv_path: Path,
    output_dir: Path | None = None
) -> list[Path]:
    """
    Generate all performance charts for one experiment.

    Creates separate charts for construction, queries,
    updates, and query speedup relative to the Naive Array.

    Returns:
        Paths to the four generated PNG images.
    """
    results, subtitle = load_results(csv_path)

    if output_dir is None:
        # Keep plots from different experiments separated.
        output_dir = (
            csv_path.parent / "plots" / csv_path.stem
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    names = [result.structure for result in results]

    build_times = [result.build_ms for result in results]
    query_times = [result.query_ms for result in results]
    update_times = [result.update_ms for result in results]

    # Find the baseline execution time independently
    # of the ordering of structures in the CSV.
    baseline_time = next(
        result.query_ms
        for result in results
        if result.structure == "Naive"
    )

    # Speedup = baseline time / measured execution time.
    speedups = [
        baseline_time / result.query_ms
        for result in results
    ]

    charts = [
        (
            "build_time.png",
            build_times,
            "Construction Time",
            "Execution Time (ms)",
            True
        ),
        (
            "query_time.png",
            query_times,
            "Range Sum Query Performance",
            "Execution Time (ms)",
            True
        ),
        (
            "update_time.png",
            update_times,
            "Point Update Performance",
            "Execution Time (ms)",
            True
        ),
        (
            "query_speedup.png",
            speedups,
            "Query Speedup Relative to Naive Array",
            "Speedup (x)",
            False
        )
    ]

    generated_files: list[Path] = []

    for filename, values, title, ylabel, log_scale in charts:

        output_path = output_dir / filename

        _create_bar_chart(
            names,
            values,
            title,
            ylabel,
            subtitle,
            output_path,
            logarithmic=log_scale
        )

        generated_files.append(output_path)

    return generated_files


def main() -> None:
    """Generate performance charts from the command line."""
    parser = argparse.ArgumentParser(
        description="Visualize benchmark CSV results."
    )

    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to the benchmark CSV file."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for generated charts."
    )

    args = parser.parse_args()

    generated_files = create_plots(
        args.csv_path,
        args.output_dir
    )

    print("\nPERFORMANCE VISUALIZATION")
    print("-" * 65)

    for path in generated_files:
        print(f"Generated: {path}")

    print("-" * 65)
    print("All charts generated successfully.")


# Importing the module must not generate charts.
if __name__ == "__main__":
    main()

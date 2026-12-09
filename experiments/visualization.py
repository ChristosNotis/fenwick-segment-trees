"""
Performance visualization for data structure benchmarks.

Reads benchmark CSV files and generates publication-ready
charts for construction, range queries, point updates,
and relative query speedup.

Uses consistent colors, typography, and axis formatting
across all experimental visualizations.
"""

import argparse
import csv

from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    NullLocator
)


# Use consistent, distinguishable colors for each data
# structure across all benchmark visualizations.
STRUCTURE_COLORS = {
    "Naive": "#64748B",
    "Fenwick": "#0072B2",
    "Segment": "#D55E00"
}


# Display descriptive names without changing the
# identifiers stored in the original benchmark CSV.
STRUCTURE_LABELS = {
    "Naive": "Naive Array",
    "Fenwick": "Fenwick Tree",
    "Segment": "Segment Tree"
}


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
        "min_value",
        "max_value",
        "min_range_length",
        "max_range_length",
        "mixed",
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


def _format_axis_value(
    value: float,
    position: int
) -> str:
    """
    Format axis values using readable decimal notation.

    Large values use thousands separators, while small
    fractional values retain their significant digits.

    Examples:
        10000 -> 10,000
        1000  -> 1,000
        0.1   -> 0.1
        0.01  -> 0.01

    The position parameter is required by FuncFormatter.
    """

    if value == 0:
        return "0"

    if abs(value) >= 1:
        return f"{value:,.2f}".rstrip("0").rstrip(".")

    # Avoid displaying very small positive values as zero.
    return f"{value:.12f}".rstrip("0").rstrip(".")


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
    Generate a publication-ready performance bar chart.

    Applies consistent colors, readable typography,
    decimal axis labels, and improved grid styling.

    Logarithmic scaling is enabled only when all values
    are strictly positive.

    Charts are exported at 300 DPI using a non-interactive
    backend for compatibility with automated experiments.

    Time complexity: O(m).
    Auxiliary space complexity: O(m), excluding rendering.

    Here, m is the number of plotted data structures.
    """

    # Resolve colors and descriptive labels independently
    # of the ordering of structures in the input CSV.
    colors = [
        STRUCTURE_COLORS.get(name, "#94A3B8")
        for name in names
    ]

    labels = [
        STRUCTURE_LABELS.get(name, name)
        for name in names
    ]

    # Create an independent figure with a clean background.
    fig = Figure(
        figsize=(10, 6),
        facecolor="#FFFFFF"
    )

    FigureCanvasAgg(fig)

    ax = fig.subplots()
    ax.set_facecolor("#FFFFFF")

    # Reserve sufficient space for axis labels,
    # titles, subtitles, and the footer.
    fig.subplots_adjust(
        left=0.15,
        right=0.96,
        top=0.79,
        bottom=0.19
    )

    # Determine whether logarithmic scaling is appropriate.
    # A logarithmic axis cannot represent zero.
    use_log_scale = (
        logarithmic
        and all(value > 0 for value in values)
    )

    if use_log_scale:

        # Use a positive lower bound because logarithmic
        # axes cannot start at zero.
        lower_bound = min(values) / 2

        ax.set_yscale("log")

        bars = ax.bar(
            labels,
            [value - lower_bound for value in values],
            bottom=lower_bound,
            color=colors,
            width=0.48,
            edgecolor="none"
        )

        # Leave sufficient space above the tallest bar
        # for its numerical annotation.
        ax.set_ylim(
            bottom=lower_bound,
            top=max(values) * 2.5
        )

        # Show only major logarithmic ticks:
        # 0.1, 1, 10, 100, 1,000, and so on.
        ax.yaxis.set_major_locator(
            LogLocator(base=10)
        )

    else:

        # Linear axes start at zero, preserving direct
        # proportional comparisons between bar heights.
        bars = ax.bar(
            labels,
            values,
            color=colors,
            width=0.48,
            edgecolor="none"
        )

        ax.set_ylim(
            bottom=0,
            top=max(max(values) * 1.25, 0.001)
        )

    # Remove minor ticks to prevent visual clutter
    # along the left side of the chart.
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())

    # Use ordinary decimal numbers instead of scientific
    # notation or powers of ten on the vertical axis.
    ax.yaxis.set_major_formatter(
        FuncFormatter(_format_axis_value)
    )

    # Establish a consistent visual hierarchy.
    fig.suptitle(
        title,
        fontsize=20,
        fontweight="bold",
        color="#0F172A",
        y=0.96
    )

    fig.text(
        0.5,
        0.875,
        subtitle,
        ha="center",
        fontsize=12,
        color="#475569"
    )

    # Explicitly identify logarithmic axes so readers
    # do not interpret bar heights as linear differences.
    axis_label = (
        f"{ylabel} (log scale)"
        if use_log_scale
        else ylabel
    )

    ax.set_ylabel(
        axis_label,
        fontsize=12,
        fontweight="normal",
        color="#334155",
        labelpad=15
    )

    # Remove unnecessary borders for a cleaner appearance.
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(1.0)

    # Draw visible dashed horizontal grid lines.
    # Keep them behind the bars to maintain readability.
    ax.grid(
        axis="y",
        which="major",
        linestyle=(0, (4, 4)),
        linewidth=1.1,
        color="#CBD5E1",
        alpha=0.95
    )

    ax.set_axisbelow(True)

    # Improve the readability of data structure names.
    ax.tick_params(
        axis="x",
        which="both",
        labelsize=12,
        length=0,
        pad=12,
        colors="#334155"
    )

    # Remove tick marks while preserving readable labels.
    ax.tick_params(
        axis="y",
        which="both",
        labelsize=11,
        length=0,
        pad=8,
        colors="#475569"
    )

    for label in ax.get_xticklabels():
        label.set_fontweight("normal")

    is_speedup = ylabel == "Speedup (x)"

    # Display measured values above the bars.
    # Each annotation uses the corresponding structure color.
    for bar, value, color in zip(bars, values, colors):

        if is_speedup:
            value_label = f"{value:,.2f}×"

        elif 0 < value < 0.001:
            # Preserve small durations that would otherwise
            # appear as zero after rounding.
            value_label = f"{value:.6f}"

        else:
            value_label = f"{value:,.3f}"

        ax.annotate(
            value_label,
            xy=(
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color=color
        )

    if is_speedup:

        # A speedup of 1 represents the baseline performance.
        ax.axhline(
            y=1,
            color="#64748B",
            linestyle=":",
            linewidth=1.3,
            alpha=0.9
        )

    # Explain how the performance metric should be interpreted.
    direction = (
        "Higher is better"
        if is_speedup
        else "Lower is better"
    )

    fig.text(
        0.5,
        0.045,
        f"{direction}  |  Fenwick & Segment Trees Benchmark",
        ha="center",
        fontsize=10,
        color="#64748B"
    )

    # Export a high-resolution image suitable for
    # technical reports and academic presentations.
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.25,
        facecolor=fig.get_facecolor()
    )

    # Release the figure contents after exporting.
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

    names = [
        result.structure
        for result in results
    ]

    build_times = [
        result.build_ms
        for result in results
    ]

    query_times = [
        result.query_ms
        for result in results
    ]

    update_times = [
        result.update_ms
        for result in results
    ]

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

    # Each configuration contains the output filename,
    # measurements, title, axis label, and scale type.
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
    """
    Generate performance charts from the command line.

    Accepts a benchmark CSV file and an optional
    destination directory for the generated images.
    """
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

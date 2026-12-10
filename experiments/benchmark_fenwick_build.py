"""
Performance comparison of original and linear-time
Fenwick Tree construction methods.

Measures construction scalability using repeated
experiments, alternating execution order, median
execution times, and full internal tree verification.

Exports raw measurements to CSV and generates
high-resolution scalability and speedup charts.
"""

import argparse
import csv
import platform

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Callable

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import FuncFormatter, NullLocator

from src.fenwick_tree import FenwickTree
from experiments.dataset_generator import generate_dataset


ORIGINAL_COLOR = "#0072B2"
OPTIMIZED_COLOR = "#009E73"


@dataclass(frozen=True, slots=True)
class BuildMeasurement:
    """
    Store one paired construction measurement.

    Both methods receive the same initial dataset.
    Execution times are recorded in nanoseconds.
    """

    size: int
    seed: int
    repetition: int
    first_method: str
    original_ns: int
    optimized_ns: int


@dataclass(frozen=True, slots=True)
class BuildSummary:
    """
    Store aggregated construction measurements.

    Speedup is calculated from the ratio of the two
    median execution times.
    """

    size: int
    original_median_ns: float
    optimized_median_ns: float
    speedup: float


def build_original(values: list[int]) -> FenwickTree:
    """
    Construct a Fenwick Tree using repeated point updates.

    Preserves the original construction algorithm
    used in the baseline benchmark.

    Time complexity: O(n log n).
    Space complexity: O(n).
    """
    fenwick = FenwickTree(len(values))

    for i, value in enumerate(values, start=1):
        fenwick.update(i, value)

    return fenwick


def _measure_build(
    builder: Callable[[list[int]], FenwickTree],
    values: list[int]
) -> tuple[FenwickTree, int]:
    """
    Measure the execution time of one construction method.

    Returns the constructed tree and elapsed nanoseconds.
    Dataset generation and correctness verification
    are excluded from the measured execution time.
    """
    start = perf_counter_ns()

    tree = builder(values)

    elapsed = perf_counter_ns() - start

    return tree, elapsed


def _measure_pair(
    values: list[int],
    optimized_first: bool
) -> tuple[int, int]:
    """
    Measure both construction methods on identical data.

    Alternating execution order helps reduce systematic
    bias caused by always measuring one method first.
    """
    if optimized_first:

        optimized, optimized_ns = _measure_build(
            FenwickTree.from_values,
            values
        )

        original, original_ns = _measure_build(
            build_original,
            values
        )

    else:

        original, original_ns = _measure_build(
            build_original,
            values
        )

        optimized, optimized_ns = _measure_build(
            FenwickTree.from_values,
            values
        )

    # Verify complete internal equivalence outside
    # both measured execution intervals.
    if original.tree != optimized.tree:
        raise RuntimeError(
            "Fenwick construction methods produced different trees"
        )

    return original_ns, optimized_ns


def run_build_benchmark(
    sizes: list[int],
    repetitions: int = 6,
    seed: int = 42
) -> list[BuildMeasurement]:
    """
    Compare both construction methods across dataset sizes.

    Performs one unrecorded warm-up pair per dataset size,
    followed by repeated paired measurements.

    The same dataset is reused across repetitions to
    isolate timing variability from input variability.

    Parameters:
        sizes: Distinct positive dataset sizes.
        repetitions: Number of measured pairs per size.
        seed: Seed used to generate reproducible datasets.

    Returns:
        Raw paired construction measurements.
    """
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("Dataset sizes must be positive")

    if len(set(sizes)) != len(sizes):
        raise ValueError("Dataset sizes must be unique")

    if repetitions <= 0:
        raise ValueError("Repetitions must be positive")

    measurements: list[BuildMeasurement] = []

    for size in sorted(sizes):

        # Generate the dataset once, outside all timers.
        values = generate_dataset(
            size=size,
            seed=seed
        )

        print(f"\nBenchmarking n = {size:,}", flush=True)

        # Execute both methods before recording measurements
        # to reduce first-run initialization effects.
        _measure_pair(
            values,
            optimized_first=False
        )

        for repetition in range(1, repetitions + 1):

            # Odd repetitions measure the original first.
            # Even repetitions measure the optimized first.
            optimized_first = repetition % 2 == 0

            original_ns, optimized_ns = _measure_pair(
                values,
                optimized_first
            )

            measurements.append(
                BuildMeasurement(
                    size=size,
                    seed=seed,
                    repetition=repetition,
                    first_method=(
                        "optimized"
                        if optimized_first
                        else "original"
                    ),
                    original_ns=original_ns,
                    optimized_ns=optimized_ns
                )
            )

            # Printing occurs only after both timers stop.
            print(
                f"  Run {repetition}/{repetitions} | "
                f"Original: {original_ns / 1_000_000:,.3f} ms | "
                f"Optimized: {optimized_ns / 1_000_000:,.3f} ms",
                flush=True
            )

    return measurements


def summarize_results(
    measurements: list[BuildMeasurement]
) -> list[BuildSummary]:
    """
    Calculate median execution times for each dataset size.

    Speedup equals the original median construction time
    divided by the optimized median construction time.

    Individual measurements remain available for
    subsequent statistical analysis.
    """
    if not measurements:
        raise ValueError("No measurements to summarize")

    grouped: dict[int, list[BuildMeasurement]] = {}

    for measurement in measurements:

        # Group repeated measurements by dataset size.
        grouped.setdefault(
            measurement.size,
            []
        ).append(measurement)

    summaries: list[BuildSummary] = []

    for size, records in sorted(grouped.items()):

        original_median = median(
            record.original_ns
            for record in records
        )

        optimized_median = median(
            record.optimized_ns
            for record in records
        )

        if original_median <= 0 or optimized_median <= 0:
            raise ValueError("Median execution times must be positive")

        summaries.append(
            BuildSummary(
                size=size,
                original_median_ns=original_median,
                optimized_median_ns=optimized_median,
                speedup=original_median / optimized_median
            )
        )

    return summaries


def export_measurements(
    measurements: list[BuildMeasurement],
    output_path: Path
) -> Path:
    """
    Export raw paired measurements and environment metadata.

    Existing result files are protected from overwriting.
    """
    if not measurements:
        raise ValueError("No measurements to export")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    environment = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "distribution": "uniform",
        "min_value": -1000,
        "max_value": 1000,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown"
    }

    rows = [
        {
            **asdict(measurement),
            **environment
        }
        for measurement in measurements
    ]

    # Exclusive creation mode preserves previous experiments.
    with output_path.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    return output_path


def _format_axis_value(
    value: float,
    position: int
) -> str:
    """
    Display ordinary decimal numbers instead of
    scientific notation or powers of ten.
    """
    if value == 0:
        return "0"

    return f"{value:,.6f}".rstrip("0").rstrip(".")


def create_build_plots(
    summaries: list[BuildSummary],
    output_dir: Path
) -> list[Path]:
    """
    Generate construction scalability and speedup charts.

    Uses the established project color palette and
    exports independent figures at 300 DPI.
    """
    if not summaries:
        raise ValueError("No summaries to visualize")

    output_dir.mkdir(parents=True, exist_ok=True)

    sizes = [summary.size for summary in summaries]

    original_times = [
        summary.original_median_ns / 1_000_000
        for summary in summaries
    ]

    optimized_times = [
        summary.optimized_median_ns / 1_000_000
        for summary in summaries
    ]

    speedups = [
        summary.speedup
        for summary in summaries
    ]

    generated_files: list[Path] = []

    for is_speedup in (False, True):

        fig = Figure(
            figsize=(10, 6),
            facecolor="#FFFFFF",
            layout="constrained"
        )

        FigureCanvasAgg(fig)

        ax = fig.subplots()
        ax.set_facecolor("#FFFFFF")

        if is_speedup:

            ax.plot(
                sizes,
                speedups,
                color=OPTIMIZED_COLOR,
                marker="o",
                markersize=8,
                linewidth=2.8,
                label="Optimized Fenwick"
            )

            # A speedup of one indicates equal performance.
            ax.axhline(
                1,
                color="#64748B",
                linestyle=":",
                linewidth=1.5,
                label="Equal performance (1×)"
            )

            ax.set_ylim(
                bottom=0,
                top=max(1, max(speedups)) * 1.25
            )

            for size, speedup in zip(sizes, speedups):

                ax.annotate(
                    f"{speedup:.2f}×",
                    xy=(size, speedup),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=11,
                    fontweight="bold",
                    color=OPTIMIZED_COLOR
                )

            title = "Fenwick Construction Speedup"
            ylabel = "Speedup (×)"
            subtitle = "Original median / Optimized median"
            filename = "fenwick_build_speedup.png"

        else:

            ax.plot(
                sizes,
                original_times,
                color=ORIGINAL_COLOR,
                marker="o",
                markersize=8,
                linewidth=2.8,
                label="Original — O(n log n)"
            )

            ax.plot(
                sizes,
                optimized_times,
                color=OPTIMIZED_COLOR,
                marker="s",
                markersize=8,
                linewidth=2.8,
                label="Optimized — O(n)"
            )

            # Logarithmic scaling helps compare execution
            # times across several orders of magnitude.
            ax.set_yscale("log")

            title = "Fenwick Construction Scalability"
            ylabel = "Median Execution Time (ms) (log scale)"
            subtitle = "Repeated measurements | Lower is better"
            filename = "fenwick_build_scalability.png"

        fig.suptitle(
            title,
            fontsize=20,
            fontweight="bold",
            color="#0F172A"
        )

        ax.set_title(
            subtitle,
            fontsize=11,
            color="#475569",
            pad=15
        )

        # Dataset sizes are logarithmically spaced.
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.margins(x=0.08)

        ax.set_xlabel(
            "Dataset Size (n) (log scale)",
            fontsize=12,
            color="#334155",
            labelpad=12
        )

        ax.set_ylabel(
            ylabel,
            fontsize=12,
            color="#334155",
            labelpad=12
        )

        # Preserve readable decimal labels on both axes.
        ax.xaxis.set_major_formatter(
            FuncFormatter(_format_axis_value)
        )

        ax.yaxis.set_major_formatter(
            FuncFormatter(_format_axis_value)
        )

        # Remove minor ticks and unnecessary axis borders.
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())

        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)

        ax.spines["bottom"].set_color("#CBD5E1")

        ax.tick_params(
            axis="both",
            which="both",
            length=0,
            labelsize=11,
            pad=8,
            colors="#475569"
        )

        # Visible dashed grid lines improve readability.
        ax.grid(
            axis="both",
            which="major",
            linestyle=(0, (4, 4)),
            linewidth=1.1,
            color="#CBD5E1",
            alpha=0.95
        )

        ax.set_axisbelow(True)

        ax.legend(
            loc="upper left",
            frameon=False,
            fontsize=10
        )

        output_path = output_dir / filename

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.25,
            facecolor="#FFFFFF"
        )

        fig.clear()

        generated_files.append(output_path)

    return generated_files


def main() -> None:
    """
    Execute the construction benchmark from the command line.

    Generates raw CSV measurements and two performance
    charts inside an independent experiment directory.
    """
    parser = argparse.ArgumentParser(
        description="Compare Fenwick construction algorithms."
    )

    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1000, 10_000, 100_000, 1_000_000]
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=6
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    measurements = run_build_benchmark(
        sizes=args.sizes,
        repetitions=args.repetitions,
        seed=args.seed
    )

    summaries = summarize_results(measurements)

    print("\nFENWICK CONSTRUCTION BENCHMARK")
    print("-" * 75)

    print(
        f"{'Dataset Size':<16}"
        f"{'Original (ms)':>18}"
        f"{'Optimized (ms)':>20}"
        f"{'Speedup':>15}"
    )

    for summary in summaries:

        print(
            f"{summary.size:<16,}"
            f"{summary.original_median_ns / 1_000_000:>18.3f}"
            f"{summary.optimized_median_ns / 1_000_000:>20.3f}"
            f"{summary.speedup:>14.2f}x"
        )

    print("-" * 75)
    print("Correctness verification: PASSED")

    # Use a unique directory to preserve previous runs.
    if args.output_dir is None:

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output_dir = (
            Path("results")
            / "fenwick_build"
            / timestamp
        )

    else:
        output_dir = args.output_dir

    csv_path = export_measurements(
        measurements,
        output_dir / "measurements.csv"
    )

    plots = create_build_plots(
        summaries,
        output_dir / "plots"
    )

    print(f"\nCSV saved to: {csv_path}")

    for path in plots:
        print(f"Generated: {path}")


# Importing this module must not execute an experiment.
if __name__ == "__main__":
    main()

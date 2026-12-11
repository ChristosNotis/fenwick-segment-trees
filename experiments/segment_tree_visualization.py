"""Visualize recursive vs iterative segment tree benchmark results."""

import argparse
import csv
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator


STRUCTURES = ("Recursive", "Iterative")
COLORS = ("#D55E00", "#0072B2")
OPERATIONS = ("Build", "Query", "Update")
TIME_FIELDS = ("build_ns", "query_ns", "update_ns")


def load_results(directory: Path):
    """Load complete repetitions and validate their configuration."""
    files = sorted(directory.glob("run_*.csv"))
    if not files:
        raise ValueError(f"No benchmark CSV files found in {directory}")

    fields = (
        "dataset_size", "dataset_seed", "workload_seed",
        "distribution", "min_value", "max_value",
        "min_range_length", "max_range_length", "mixed",
        "num_queries", "num_updates", "python_version",
        "python_implementation", "platform", "processor",
        "architecture", "query_checksum", "final_sum"
    )
    reference = None
    measurements = {name: [] for name in STRUCTURES}

    for path in files:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        if len(rows) != 2 or {row["structure"] for row in rows} != set(STRUCTURES):
            raise ValueError(f"Invalid structures in {path}")
        if rows[0]["timestamp_utc"] != rows[1]["timestamp_utc"]:
            raise ValueError(f"Different experiments in {path}")

        for row in rows:
            configuration = tuple(row[field] for field in fields)
            if reference is None:
                reference = configuration
            elif configuration != reference:
                raise ValueError(f"Inconsistent benchmark data in {path}")

            times = tuple(int(row[field]) for field in TIME_FIELDS)
            if any(time <= 0 for time in times):
                raise ValueError(f"Nonpositive execution time in {path}")
            measurements[row["structure"]].append(times)

    metadata = dict(zip(fields, reference))
    medians = {
        name: tuple(median(run[i] for run in runs) for i in range(3))
        for name, runs in measurements.items()
    }
    subtitle = (
        f"n = {int(metadata['dataset_size']):,} | "
        f"Queries = {int(metadata['num_queries']):,} | "
        f"Updates = {int(metadata['num_updates']):,} | "
        f"{len(files)} repetitions"
    )
    return medians, subtitle


def create_chart(labels, values, colors, title, ylabel, subtitle,
                 output_path, direction, unit="", baseline=None):
    """Create a linear-scale bar chart with readable decimal labels."""
    fig = Figure(figsize=(10, 6), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.subplots_adjust(left=0.15, right=0.96, top=0.79, bottom=0.19)

    bars = ax.bar(labels, values, color=colors, width=0.48)
    low = min(0, min(values))
    high = max(0, max(values), baseline if baseline is not None else 0)
    span = high - low or 1
    ax.set_ylim(low - 0.22 * span if low < 0 else 0, high + 0.28 * span)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{value:,.12f}".rstrip("0").rstrip(".")
    ))
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=(0, (4, 4)), color="#A8B5C5",
            linewidth=1.1, alpha=0.95)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="both", length=0, labelsize=12,
                   pad=10, colors="#475569")
    ax.set_ylabel(ylabel, fontsize=12, color="#334155", labelpad=15)

    if baseline is not None:
        ax.axhline(baseline, color="#64748B", linestyle=":", linewidth=1.5)

    for bar, value, color in zip(bars, values, colors):
        digits = 3 if unit == " ms" else 2
        if unit == " ms" and 0 < abs(value) < 0.001:
            digits = 6
        ax.annotate(f"{value:,.{digits}f}{unit}",
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 8 if value >= 0 else -8),
                    textcoords="offset points", ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=12, fontweight="bold", color=color)

    fig.suptitle(title, fontsize=20, fontweight="bold", color="#0F172A", y=0.96)
    fig.text(0.5, 0.875, subtitle, ha="center", fontsize=12, color="#475569")
    fig.text(0.5, 0.045, f"{direction} | Fenwick & Segment Trees Benchmark",
             ha="center", fontsize=10, color="#64748B")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    fig.clear()


def create_plots(directory: Path, output_dir: Path | None = None):
    medians, subtitle = load_results(directory)
    recursive = medians["Recursive"]
    iterative = medians["Iterative"]
    if output_dir is None:
        output_dir = directory.parent / "plots" / directory.name
    output_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    for i, (filename, title) in enumerate((
        ("build_time.png", "Construction Time"),
        ("query_time.png", "Range Sum Query Performance"),
        ("update_time.png", "Point Update Performance"),
    )):
        path = output_dir / filename
        create_chart(STRUCTURES, [recursive[i] / 1e6, iterative[i] / 1e6],
                     COLORS, title, "Execution Time (ms)", subtitle, path,
                     "Lower is better", unit=" ms")
        generated.append(path)

    speedups = [r / i for r, i in zip(recursive, iterative)]
    reductions = [(1 - i / r) * 100 for r, i in zip(recursive, iterative)]

    for filename, values, title, ylabel, unit, baseline in (
        ("speedup.png", speedups, "Iterative Segment Tree Speedup", "Speedup (x)", "×", 1),
        ("time_reduction.png", reductions, "Execution Time Reduction", "Time Reduction (%)", "%", 0),
    ):
        path = output_dir / filename
        create_chart(OPERATIONS, values, [COLORS[1]] * 3, title, ylabel,
                     subtitle, path, "Higher is better", unit, baseline)
        generated.append(path)

    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    print("\nSEGMENT TREE PERFORMANCE VISUALIZATION")
    print("-" * 65)
    for path in create_plots(args.results_dir, args.output_dir):
        print(f"Generated: {path}")
    print("-" * 65)
    print("All charts generated successfully.")


if __name__ == "__main__":
    main()

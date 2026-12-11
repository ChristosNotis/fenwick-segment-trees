"""Plot median build, query and update times from scalability benchmark CSVs."""

import argparse
import csv
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator


STYLES = {
    "Naive": ("Naive Array", "#64748B", "o"),
    "Fenwick": ("Fenwick Tree (Linear Build)", "#0072B2", "s"),
    "Recursive": ("Recursive Segment Tree", "#D55E00", "^"),
    "Iterative": ("Iterative Segment Tree", "#009E73", "D"),
}
TIME_FIELDS = ("build_ns", "query_ns", "update_ns")
COMMON_FIELDS = (
    "dataset_seed", "workload_seed", "distribution", "min_value",
    "max_value", "min_range_length", "mixed", "num_queries", "num_updates",
    "python_version", "python_implementation", "platform", "processor",
    "architecture",
)


def load_results(directory: Path):
    """Validate complete repetitions, then aggregate times by size and structure."""
    groups = sorted(directory.glob("n_*/run_*.csv"))
    if not groups:
        raise ValueError(f"No scalability CSV files found in {directory}")

    records = {}
    common = None
    checks = {}
    repetitions = {}
    for path in groups:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if len(rows) != len(STYLES) or {r["structure"] for r in rows} != set(STYLES):
            raise ValueError(f"Missing or duplicate structures: {path}")
        size = int(path.parent.name.removeprefix("n_"))
        if size <= 0:
            raise ValueError(f"Invalid dataset size: {path}")
        if len({r["timestamp_utc"] for r in rows}) != 1:
            raise ValueError(f"Different experiments in {path}")
        repetitions.setdefault(size, set()).add(path.name)
        for row in rows:
            config = tuple(row[field] for field in COMMON_FIELDS)
            if common is None:
                common = config
            elif config != common:
                raise ValueError(f"Inconsistent experiment configuration: {path}")
            if (int(row["dataset_size"]) != size or
                    int(row["max_range_length"]) != size):
                raise ValueError(f"Inconsistent dataset/range size: {path}")
            check = (row["query_checksum"], row["final_sum"])
            if checks.setdefault(size, check) != check:
                raise ValueError(f"Inconsistent correctness checks: {path}")
            times = tuple(int(row[field]) for field in TIME_FIELDS)
            if any(t <= 0 for t in times):
                raise ValueError(f"Nonpositive execution time: {path}")
            records.setdefault(size, {}).setdefault(row["structure"], []).append(times)

    sizes = sorted(records)
    expected_runs = repetitions[sizes[0]]
    if any(repetitions[n] != expected_runs for n in sizes):
        raise ValueError("All dataset sizes must have the same repetition files")
    # Detect missing intermediate run numbers (including run_01).
    if expected_runs != {f"run_{i:02d}.csv" for i in range(1, len(expected_runs) + 1)}:
        raise ValueError("Missing or invalid repetition filenames")
    metadata = dict(zip(COMMON_FIELDS, common))
    if int(metadata["num_queries"]) <= 0 or int(metadata["num_updates"]) <= 0:
        raise ValueError("Operation counts must be positive")
    medians = {
        name: [tuple(median(run[i] for run in records[n][name]) / 1e6
                     for i in range(len(TIME_FIELDS))) for n in sizes]
        for name in STYLES
    }
    subtitle = (f"Queries = {int(metadata['num_queries']):,} | "
                f"Updates = {int(metadata['num_updates']):,} | "
                f"{len(expected_runs)} repetitions per size")
    return sizes, medians, subtitle


def decimal_tick(value, _position):
    """Display ordinary decimal labels, including fractional milliseconds."""
    return f"{value:,.12f}".rstrip("0").rstrip(".")


def create_chart(sizes, medians, field_index, title, subtitle, output_path):
    """Use log-log axes to display wide time and input-size ranges clearly."""
    fig = Figure(figsize=(10, 6), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.subplots_adjust(left=0.15, right=0.96, top=0.77, bottom=0.25)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for name, (label, color, marker) in STYLES.items():
        ax.plot(sizes, [row[field_index] for row in medians[name]],
                label=label, color=color, marker=marker, markersize=7,
                linewidth=2.2, markeredgecolor="white", markeredgewidth=0.6)

    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.margins(x=0.06, y=0.12)
    ax.set_axisbelow(True)
    ax.grid(which="major", axis="both", linestyle=(0, (4, 4)),
            color="#A8B5C5", linewidth=1.05, alpha=0.95)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="both", length=0, labelsize=11, pad=8, colors="#475569")
    ax.set_xlabel("Dataset Size (n) — log scale", fontsize=12, color="#334155", labelpad=10)
    ax.set_ylabel("Median Execution Time (ms) — log scale", fontsize=12,
                  color="#334155", labelpad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2,
              frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=20, fontweight="bold", color="#0F172A", y=0.96)
    fig.text(0.5, 0.875, subtitle, ha="center", fontsize=12, color="#475569")
    fig.text(0.5, 0.025, "Lower is better | Fenwick & Segment Trees Benchmark",
             ha="center", fontsize=10, color="#64748B")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.25)
    fig.clear()


def create_plots(directory: Path, output_dir: Path | None = None):
    sizes, medians, subtitle = load_results(directory)
    if output_dir is None:
        output_dir = directory.parent / "plots" / directory.name
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (filename, title) in enumerate((
        ("build_scalability.png", "Construction Scalability"),
        ("query_scalability.png", "Range Sum Query Scalability"),
        ("update_scalability.png", "Point Update Scalability"),
    )):
        path = output_dir / filename
        create_chart(sizes, medians, i, title, subtitle, path)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    print("\nSCALABILITY VISUALIZATION")
    print("-" * 65)
    for path in create_plots(args.results_dir, args.output_dir):
        print(f"Generated: {path}")
    print("-" * 65)
    print("All charts generated successfully.")


if __name__ == "__main__":
    main()

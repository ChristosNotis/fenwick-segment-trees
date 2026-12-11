"""Measure incremental Python allocations during data structure construction."""

import argparse
import csv
import gc
import platform
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from src.fenwick_tree import FenwickTree
from src.iterative_segment_tree import IterativeSegmentTree
from src.naive import NaiveArray
from src.segment_tree import SegmentTree
from experiments.dataset_generator import generate_dataset


STRUCTURES = {
    "Naive": NaiveArray,
    "Fenwick": FenwickTree.from_values,
    "Recursive": SegmentTree,
    "Iterative": IterativeSegmentTree,
}
LABELS = {
    "Naive": "Naive Array",
    "Fenwick": "Fenwick Tree (Linear Build)",
    "Recursive": "Recursive Segment Tree",
    "Iterative": "Iterative Segment Tree",
}
COLORS = dict(zip(STRUCTURES, ("#64748B", "#0072B2", "#D55E00", "#009E73")))
MARKERS = dict(zip(STRUCTURES, ("o", "s", "^", "D")))
MIB = 1024 ** 2


def measure_structure(name, values, expected_sum):
    """Measure new traced allocations; existing input objects are excluded."""
    factory = STRUCTURES[name]
    if tracemalloc.is_tracing():
        raise RuntimeError("Run profiling without an active tracemalloc session")

    # Collect unrelated garbage before starting a fresh tracing session.
    gc.collect()
    tracemalloc.start(1)
    try:
        structure = factory(values)
        retained_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Inspect the structure only after the memory sample has been captured.
    n = len(values)
    storage = structure.values if name == "Naive" else structure.tree
    slots = len(storage)
    expected_slots = {
        "Naive": n, "Fenwick": n + 1,
        "Recursive": 4 * n, "Iterative": 2 * n,
    }[name]
    if slots != expected_slots:
        raise RuntimeError(f"Unexpected storage capacity: {name}")

    query = structure.range_sum if name == "Fenwick" else structure.query
    if (query(1, n) != expected_sum
            or query(1, 1) != values[0]
            or query(n, n) != values[-1]):
        raise RuntimeError(f"Incorrect construction: {name}")
    if not 0 < retained_bytes <= peak_bytes:
        raise RuntimeError(f"Invalid memory sample: {name}")

    # No tree or bound method is returned: the next measurement starts fresh.
    return slots, retained_bytes, peak_bytes


def summarize(rows, sizes):
    """Aggregate raw byte measurements using the median of repetitions."""
    result = {}
    for n in sizes:
        for name in STRUCTURES:
            samples = [r for r in rows
                       if r["dataset_size"] == n and r["structure"] == name]
            result[n, name] = {
                "allocated_slots": samples[0]["allocated_slots"],
                "retained_bytes": median(r["retained_bytes"] for r in samples),
                "peak_bytes": median(r["peak_bytes"] for r in samples),
            }
    return result


def print_summary(summary, sizes):
    for n in sizes:
        print(f"\nMEDIAN MEMORY (n = {n:,})")
        print(f"{'Structure':<15}{'Slots':>15}{'Retained (MiB)':>19}{'Peak (MiB)':>16}")
        for name in STRUCTURES:
            r = summary[n, name]
            print(f"{name:<15}{r['allocated_slots']:>15,}"
                  f"{r['retained_bytes'] / MIB:>19.6f}"
                  f"{r['peak_bytes'] / MIB:>16.6f}")
        recursive = summary[n, "Recursive"]["retained_bytes"]
        iterative = summary[n, "Iterative"]["retained_bytes"]
        print(f"Iterative retained memory reduction: {(1 - iterative / recursive) * 100:.2f}%")


def create_plots(summary, sizes, repetitions, directory):
    """Create two charts after all memory tracing has finished."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullLocator

    def setup(title, subtitle, ylabel, bottom=0.19):
        fig = Figure(figsize=(10, 6), facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        fig.subplots_adjust(left=0.16, right=0.95, top=0.79, bottom=bottom)
        fig.suptitle(title, fontsize=20, fontweight="bold", color="#0F172A", y=0.96)
        fig.text(0.5, 0.875, subtitle, ha="center", fontsize=12, color="#475569")
        ax.set_ylabel(ylabel, fontsize=12, color="#334155", labelpad=12)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="both", length=0, labelsize=11, pad=9, colors="#475569")
        ax.set_axisbelow(True)
        ax.grid(axis="y", which="major", linestyle=(0, (4, 4)),
                linewidth=1.1, color="#A8B5C5", alpha=0.95)
        return fig, ax

    def save(fig, filename, footer):
        fig.text(0.5, 0.035, footer, ha="center", fontsize=10, color="#64748B")
        path = directory / filename
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.25)
        fig.clear()
        print(f"Generated: {path}")

    def decimal(value, _):
        return f"{value:,.12f}".rstrip("0").rstrip(".")

    fig, ax = setup(
        "Retained Memory Scalability",
        f"{repetitions} repetitions per size | Existing input allocations excluded",
        "Median Retained Memory (MiB) — log scale", bottom=0.31,
    )
    for name in STRUCTURES:
        ax.plot(sizes, [summary[n, name]["retained_bytes"] / MIB for n in sizes],
                color=COLORS[name], marker=MARKERS[name], linewidth=2.2,
                markersize=7, markeredgecolor="white", label=LABELS[name])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(decimal))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x", which="major", linestyle=(0, (4, 4)),
            linewidth=1.1, color="#A8B5C5", alpha=0.95)
    ax.set_xlabel("Dataset Size (n) — log scale", fontsize=12, color="#334155", labelpad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              frameon=False, fontsize=10)
    save(fig, "memory_scalability.png", "Lower is better | Incremental Python allocations (tracemalloc)")

    # Prefer the assignment's input size, including for comparison with the baseline.
    n = 100_000 if 100_000 in sizes else max(sizes)
    fig, ax = setup("Storage Capacity Comparison", f"n = {n:,} | Internal array lengths",
                    "Allocated Slots")
    names = list(STRUCTURES)
    slots = [summary[n, name]["allocated_slots"] for name in names]
    bars = ax.bar(["Naive", "Fenwick", "Recursive", "Iterative"], slots,
                  color=[COLORS[name] for name in names], width=0.48)
    ax.set_ylim(0, max(slots) * 1.25)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.minorticks_off()
    for bar, count, name in zip(bars, slots, names):
        ax.annotate(f"{count:,}", (bar.get_x() + bar.get_width() / 2, count),
                    xytext=(0, 8), textcoords="offset points", ha="center",
                    va="bottom", color=COLORS[name], fontsize=12, fontweight="bold")
    save(fig, "storage_capacity.png", "Lower is better | Slot counts, not total memory in bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000, 100000, 1000000])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/memory_profiling"))
    parser.add_argument("--no-plots", action="store_true", help="Only collect and export measurements")
    args = parser.parse_args()
    sizes = sorted(args.sizes)
    if min(sizes) <= 0 or args.repetitions <= 0 or len(set(sizes)) != len(sizes):
        parser.error("Sizes must be unique and positive; repetitions must be positive")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}. Choose a new --output-dir.")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    names = list(STRUCTURES)
    rows = []
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_seed": args.seed, "distribution": "uniform",
        "min_value": -1000, "max_value": 1000,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(), "processor": platform.processor() or "unknown",
        "architecture": platform.machine(),
        "profiling_method": "tracemalloc_build_incremental",
    }
    print("\nMEMORY PROFILING BENCHMARK")
    print(f"Sizes: {', '.join(f'{n:,}' for n in sizes)}")
    print(f"Repetitions: {args.repetitions} | Seed: {args.seed}")
    for n in sizes:
        # The input already exists when each tracing session starts.
        values = generate_dataset(size=n, distribution="uniform", min_value=-1000,
                                  max_value=1000, seed=args.seed)
        expected_sum = sum(values)
        print(f"\nDATASET SIZE: {n:,}")
        for rep in range(args.repetitions):
            offset = rep % len(names)
            for name in names[offset:] + names[:offset]:
                slots, retained, peak = measure_structure(name, values, expected_sum)
                rows.append({**metadata, "dataset_size": n, "repetition": rep + 1,
                             "structure": name, "allocated_slots": slots,
                             "retained_bytes": retained, "peak_bytes": peak})
                print(f"Run {rep + 1} | {name:<10} | Retained: {retained / MIB:10.6f} MiB"
                      f" | Peak: {peak / MIB:10.6f} MiB | Slots: {slots:,}", flush=True)
            print("Correctness verification: PASSED", flush=True)
        del values

    path = args.output_dir / "memory_profile.csv"
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRaw results saved to: {path}")
    summary = summarize(rows, sizes)
    print_summary(summary, sizes)
    if not args.no_plots:
        plots = args.output_dir / "plots"
        plots.mkdir()
        create_plots(summary, sizes, args.repetitions, plots)
    print("\nAll memory experiments completed successfully.")


if __name__ == "__main__":
    main()

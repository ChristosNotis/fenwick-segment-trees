"""Compare mixed range-sum workloads and maximum query range lengths."""

import argparse
import csv
import gc
import platform
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from experiments.dataset_generator import generate_dataset
from experiments.workload_generator import Query, Update, generate_workload
from experiments.scalability_benchmark import STRUCTURES


WORKLOADS = {"Query-intensive": 90, "Balanced": 50, "Update-intensive": 10}
RANGES = {"Short": 1, "Medium": 10, "Long": 100}
LABELS = {
    "Naive": "Naive Array",
    "Fenwick": "Fenwick Tree (Linear Build)",
    "Recursive": "Recursive Segment Tree",
    "Iterative": "Iterative Segment Tree",
}
COLORS = dict(zip(LABELS, ("#64748B", "#0072B2", "#D55E00", "#009E73")))
MARKERS = dict(zip(LABELS, ("o", "s", "^", "D")))


def prepare_reference(values, workload):
    """Replay the original mixed sequence with an independent Python list."""
    reference = values.copy()
    answers = []
    touched = set()
    assignments = []
    deltas = []
    for op in workload:
        if isinstance(op, Query):
            answers.append(sum(reference[op.l - 1:op.r]))
            entry = (True, op.l, op.r)
            assignments.append(entry)
            deltas.append(entry)
        elif isinstance(op, Update):
            # Check the workload generator's delta before timing any structure.
            if op.delta != op.val - reference[op.i - 1]:
                raise RuntimeError("Invalid workload delta")
            reference[op.i - 1] = op.val
            touched.add(op.i)
            assignments.append((False, op.i, op.val))
            deltas.append((False, op.i, op.delta))
        else:
            raise TypeError("Unexpected operation")
    final_values = {i: reference[i - 1] for i in sorted(touched)}
    return answers, sum(reference), final_values, assignments, deltas


def measure(name, values, operations, expected_answers, expected_sum, final_values):
    """Time construction and the complete mixed workload separately."""
    gc.collect()
    start = perf_counter_ns()
    structure = STRUCTURES[name](values)
    build_ns = perf_counter_ns() - start

    query = structure.range_sum if name == "Fenwick" else structure.query
    update = structure.update
    answers = []
    append = answers.append

    # No per-operation timer or reference calculations in this loop.
    start = perf_counter_ns()
    for is_query, a, b in operations:
        if is_query:
            append(query(a, b))
        else:
            update(a, b)
    workload_ns = perf_counter_ns() - start

    if answers != expected_answers:
        raise RuntimeError(f"Incorrect mixed query answers: {name}")
    final_sum = query(1, len(values))
    if final_sum != expected_sum:
        raise RuntimeError(f"Incorrect final sum: {name}")
    for i, val in final_values.items():
        if query(i, i) != val:
            raise RuntimeError(f"Incorrect final value: {name}, index {i}")
    if min(build_ns, workload_ns) <= 0:
        raise RuntimeError(f"Nonpositive timing: {name}")
    return build_ns, workload_ns, sum(answers), final_sum


def summarize(rows):
    """Return median workload durations in milliseconds for every scenario."""
    return {
        (workload, length, name): median(
            row["workload_ns"] for row in rows
            if row["workload"] == workload and row["range_type"] == length
            and row["structure"] == name
        ) / 1e6
        for workload in WORKLOADS for length in RANGES for name in STRUCTURES
    }


def create_plots(summary, args, directory):
    """Plot two controlled slices through the full factorial experiment."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator

    def plot(filename, title, labels, xlabel, subtitle, keys):
        fig = Figure(figsize=(10, 6), facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        fig.subplots_adjust(left=0.16, right=0.95, top=0.79, bottom=0.32)
        positions = list(range(len(labels)))
        for name in STRUCTURES:
            ax.plot(positions, [summary[(*key, name)] for key in keys],
                    label=LABELS[name], color=COLORS[name], marker=MARKERS[name],
                    linewidth=2.2, markersize=7, markeredgecolor="white")
        ax.set_yscale("log")
        ax.set_xlim(-0.15, len(labels) - 0.85)
        ax.xaxis.set_major_locator(FixedLocator(positions))
        ax.set_xticks(positions, labels)
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:,.12f}".rstrip("0").rstrip(".")
        ))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.grid(axis="both", which="major", linestyle=(0, (4, 4)),
                linewidth=1.1, color="#A8B5C5", alpha=0.95)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="both", length=0, labelsize=11, pad=9, colors="#475569")
        ax.set_xlabel(xlabel, fontsize=12, color="#334155", labelpad=10)
        ax.set_ylabel("Median Workload Time (ms) — log scale", fontsize=12,
                      color="#334155", labelpad=12)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
                  frameon=False, fontsize=10)
        fig.suptitle(title, fontsize=20, fontweight="bold", color="#0F172A", y=0.96)
        fig.text(0.5, 0.875, subtitle, ha="center", fontsize=11, color="#475569")
        fig.text(0.5, 0.035, "Lower is better | Mixed operations | Construction excluded",
                 ha="center", fontsize=10, color="#64748B")
        path = directory / filename
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.25)
        fig.clear()
        print(f"Generated: {path}")

    common = f"n = {args.size:,} | {args.operations:,} operations | {args.repetitions} repetitions"
    plot("workload_comparison.png", "Mixed Workload Performance",
         ["90% Q / 10% U", "50% Q / 50% U", "10% Q / 90% U"],
         "Query / Update Mix", common + " | Range cap: 100%",
         [(workload, "Long") for workload in WORKLOADS])
    plot("range_length_comparison.png", "Query Range Length Impact",
         [f"{name} (≤{percent}%)" for name, percent in RANGES.items()],
         "Maximum Query Length (% of n)", common + " | 50% queries / 50% updates",
         [("Balanced", length) for length in RANGES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--operations", type=int, default=2_000)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/workload_analysis"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.size < 100 or args.operations <= 0 or args.operations % 10 or args.repetitions <= 0:
        parser.error("Size must be at least 100; operations must be a positive multiple of 10; repetitions must be positive")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {args.output_dir}. Choose a new --output-dir.")

    values = generate_dataset(size=args.size, distribution="uniform", min_value=-1000,
                              max_value=1000, seed=args.seed)
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_size": args.size, "dataset_seed": args.seed, "workload_seed": args.seed + 1,
        "distribution": "uniform", "min_value": -1000, "max_value": 1000,
        "mixed": True, "total_operations": args.operations,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(), "processor": platform.processor() or "unknown",
        "architecture": platform.machine(),
    }
    rows = []
    names = list(STRUCTURES)
    print("\nWORKLOAD & RANGE LENGTH BENCHMARK")
    print(f"Size: {args.size:,} | Operations: {args.operations:,} | Repetitions: {args.repetitions}")

    for workload_name, query_pct in WORKLOADS.items():
        q = args.operations * query_pct // 100
        u = args.operations - q
        for range_name, range_pct in RANGES.items():
            cap = args.size * range_pct // 100
            workload = generate_workload(values=values, num_queries=q, num_updates=u,
                                         min_value=-1000, max_value=1000, min_range_length=1,
                                         max_range_length=cap, seed=args.seed + 1, mixed=True)
            expected, total, final_values, assignments, deltas = prepare_reference(values, workload)
            mean_length = sum(op.r - op.l + 1 for op in workload if isinstance(op, Query)) / q
            print(f"\n{workload_name} | {range_name} | Q={q:,} U={u:,} | Max range={cap:,}")
            scenario_rows = []
            for rep in range(args.repetitions):
                # Rotate across both scenarios and repetitions to reduce order bias.
                offset = (len(rows) // len(names)) % len(names)
                for order, name in enumerate(names[offset:] + names[:offset], start=1):
                    operations = deltas if name == "Fenwick" else assignments
                    build, elapsed, checksum, final_sum = measure(
                        name, values, operations, expected, total, final_values)
                    row = {**metadata, "workload": workload_name, "query_percent": query_pct,
                           "num_queries": q, "num_updates": u, "range_type": range_name,
                           "range_percent": range_pct, "min_range_length": 1,
                           "max_range_length": cap, "mean_query_length": mean_length,
                           "repetition": rep + 1, "execution_order": order, "structure": name,
                           "build_ns": build, "workload_ns": elapsed,
                           "query_checksum": checksum, "final_sum": final_sum}
                    rows.append(row)
                    scenario_rows.append(row)
                    print(f"Run {rep + 1} | {name:<10} | Build: {build / 1e6:10.3f} ms"
                          f" | Mixed: {elapsed / 1e6:10.3f} ms", flush=True)
                print("Correctness verification: PASSED", flush=True)
            for name in names:
                m = median(r["workload_ns"] for r in scenario_rows if r["structure"] == name) / 1e6
                print(f"Median {name:<10}: {m:10.3f} ms")

    path = args.output_dir / "workload_profile.csv"
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRaw results saved to: {path} ({len(rows)} rows)")
    if not args.no_plots:
        directory = args.output_dir / "plots"
        directory.mkdir()
        create_plots(summarize(rows), args, directory)
    print("All workload experiments completed successfully.")


if __name__ == "__main__":
    main()

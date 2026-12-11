"""Compare range-sum data structures across increasing input sizes."""

import argparse
from itertools import accumulate
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from src.fenwick_tree import FenwickTree
from src.iterative_segment_tree import IterativeSegmentTree
from src.naive import NaiveArray
from src.segment_tree import SegmentTree
from experiments.benchmark import BenchmarkResult
from experiments.dataset_generator import generate_dataset
from experiments.result_exporter import BenchmarkMetadata, export_results
from experiments.workload_generator import Query, Update, generate_workload


# Use the optimized Fenwick construction; all structures support sums.
STRUCTURES = {
    "Naive": NaiveArray,
    "Fenwick": FenwickTree.from_values,
    "Recursive": SegmentTree,
    "Iterative": IterativeSegmentTree,
}


def benchmark_structure(name, values, queries, updates,
                        expected_answers, expected_final_sum, final_updates):
    """Time the three phases and verify results outside timed sections."""
    factory = STRUCTURES[name]

    start = perf_counter_ns()
    structure = factory(values)
    build_ns = perf_counter_ns() - start

    query = structure.range_sum if name == "Fenwick" else structure.query
    update = structure.update

    start = perf_counter_ns()
    answers = [query(l, r) for l, r in queries]
    query_ns = perf_counter_ns() - start

    start = perf_counter_ns()
    for i, value in updates:
        update(i, value)
    update_ns = perf_counter_ns() - start

    if answers != expected_answers:
        raise RuntimeError(f"Incorrect query answers: {name}")

    final_sum = query(1, len(values))
    if final_sum != expected_final_sum:
        raise RuntimeError(f"Incorrect final sum: {name}")

    for i, value in final_updates.items():
        if query(i, i) != value:
            raise RuntimeError(f"Incorrect point update: {name}, index {i}")

    return BenchmarkResult(
        structure=name,
        build_ns=build_ns,
        query_ns=query_ns,
        update_ns=update_ns,
        num_queries=len(queries),
        num_updates=len(updates),
        query_checksum=sum(answers),
        final_sum=final_sum,
    )


def run_size(size, args):
    """Run repetitions at one input size with identical data and operations."""
    metadata = BenchmarkMetadata(
        dataset_size=size,
        dataset_seed=args.seed,
        workload_seed=args.seed + 1,
        max_range_length=size,
    )
    values = generate_dataset(
        size=size,
        distribution=metadata.distribution,
        min_value=metadata.min_value,
        max_value=metadata.max_value,
        seed=metadata.dataset_seed,
    )
    workload = generate_workload(
        values=values,
        num_queries=args.queries,
        num_updates=args.updates,
        min_value=metadata.min_value,
        max_value=metadata.max_value,
        min_range_length=metadata.min_range_length,
        max_range_length=metadata.max_range_length,
        seed=metadata.workload_seed,
        mixed=False,
    )
    queries = [(op.l, op.r) for op in workload if isinstance(op, Query)]
    assignments = [(op.i, op.val) for op in workload if isinstance(op, Update)]
    deltas = [(op.i, op.delta) for op in workload if isinstance(op, Update)]

    # Independent reference, excluded from all timed sections.
    # Prefix sums give exact answers to every initial range query.
    prefix = list(accumulate(values, initial=0))
    expected_answers = [prefix[r] - prefix[l - 1] for l, r in queries]
    initial_sum = prefix[-1]
    del prefix

    # The last assignment wins when an index is updated repeatedly.
    final_updates = dict(assignments)
    expected_final_sum = initial_sum + sum(
        val - values[i - 1] for i, val in final_updates.items()
    )

    names = list(STRUCTURES)
    measurements = {name: [] for name in names}
    print(f"\nDATASET SIZE: {size:,}")
    print("-" * 76)

    for rep in range(args.repetitions):
        print(f"Repetition {rep + 1}/{args.repetitions}")
        # Rotate the execution order between repetitions.
        offset = rep % len(names)
        order = names[offset:] + names[:offset]
        results = {}

        for name in order:
            updates = deltas if name == "Fenwick" else assignments
            result = benchmark_structure(
                name, values, queries, updates,
                expected_answers, expected_final_sum, final_updates,
            )
            results[name] = result
            measurements[name].append(result)
            print(
                f"{name:<12} | Build: {result.build_ns / 1e6:10.3f} ms"
                f" | Query: {result.query_ns / 1e6:10.3f} ms"
                f" | Update: {result.update_ns / 1e6:10.3f} ms"
            )

        path = export_results(
            [results[name] for name in names],
            metadata,
            args.output_dir / f"n_{size}" / f"run_{rep + 1:02d}.csv",
        )
        print(f"Correctness verification: PASSED | {path}")

    print(f"\nMEDIAN PERFORMANCE (n = {size:,})")
    print(f"{'Structure':<16}{'Build (ms)':>16}{'Query (ms)':>16}{'Update (ms)':>16}")
    for name in names:
        records = measurements[name]
        times = [median(getattr(r, field) for r in records) / 1e6
                 for field in ('build_ns', 'query_ns', 'update_ns')]
        print(f"{name:<16}" + "".join(f"{time:>16.3f}" for time in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[1_000, 10_000, 100_000, 1_000_000])
    parser.add_argument("--queries", type=int, default=1_000)
    parser.add_argument("--updates", type=int, default=1_000)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/scalability"))
    args = parser.parse_args()

    if min(*args.sizes, args.queries, args.updates, args.repetitions) <= 0:
        parser.error("Sizes, operation counts and repetitions must be positive")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("Dataset sizes must be unique")

    # Protect existing results before doing any measurements.
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {args.output_dir}. "
                     "Choose a new --output-dir.")

    print("\nSCALABILITY BENCHMARK")
    print(f"Sizes: {', '.join(f'{size:,}' for size in args.sizes)}")
    print(f"Queries: {args.queries:,} | Updates: {args.updates:,}")
    print(f"Repetitions: {args.repetitions} | Seed: {args.seed}")

    for size in sorted(args.sizes):
        run_size(size, args)

    print(f"\nAll experiments completed successfully: {args.output_dir}")


if __name__ == "__main__":
    main()

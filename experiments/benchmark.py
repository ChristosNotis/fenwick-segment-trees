"""
Performance benchmarking for range sum data structures.

Measures construction, range queries, and point updates
under identical datasets and workloads.
"""

import argparse

from dataclasses import dataclass
from time import perf_counter_ns

from src.fenwick_tree import FenwickTree
from src.segment_tree import SegmentTree
from src.naive import NaiveArray

from pathlib import Path

from experiments.result_exporter import (
    BenchmarkMetadata,
    export_results
)

from experiments.dataset_generator import generate_dataset
from experiments.workload_generator import (
    Query,
    Update,
    Operation,
    generate_workload
)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """
    Store performance measurements for one data structure.

    All execution times are recorded in nanoseconds.
    Checksums provide additional correctness information.
    """

    structure: str
    build_ns: int
    query_ns: int
    update_ns: int
    num_queries: int
    num_updates: int
    query_checksum: int
    final_sum: int


def _build_fenwick(values: list[int]) -> FenwickTree:
    """
    Construct a Fenwick Tree from the initial dataset.

    Time complexity: O(n log n).
    Space complexity: O(n).
    """
    fenwick = FenwickTree(len(values))

    # The current Fenwick implementation starts with zeros,
    # so each initial value is inserted through an update.
    for i, value in enumerate(values, start=1):
        fenwick.update(i, value)

    return fenwick


def _benchmark_structure(
    name: str,
    values: list[int],
    queries: list[tuple[int, int]],
    updates: list[tuple[int, int]]
) -> tuple[BenchmarkResult, list[int]]:
    """
    Measure construction, queries, and updates separately.

    Operation generation and correctness comparisons
    are excluded from the measured execution times.

    Returns the measurements and individual query results.
    """

    # Measure construction independently from other operations.
    start = perf_counter_ns()

    if name == "Fenwick":
        structure = _build_fenwick(values)

    elif name == "Segment":
        structure = SegmentTree(values, "sum")

    elif name == "Naive":
        structure = NaiveArray(values, "sum")

    else:
        raise ValueError("Unsupported data structure")

    build_ns = perf_counter_ns() - start

    # Resolve method differences before timing to avoid
    # repeated type checks inside the benchmark loops.
    if isinstance(structure, FenwickTree):
        query_method = structure.range_sum
    else:
        query_method = structure.query

    update_method = structure.update

    # Measure the complete batch of range queries.
    # Retain the answers for correctness verification.
    start = perf_counter_ns()

    answers = [
        query_method(l, r)
        for l, r in queries
    ]

    query_ns = perf_counter_ns() - start

    # Measure updates without including delta calculation
    # or workload generation in the timed section.
    start = perf_counter_ns()

    for i, value in updates:
        update_method(i, value)

    update_ns = perf_counter_ns() - start

    # Verify the final aggregate outside the timed section.
    final_sum = query_method(1, len(values))

    result = BenchmarkResult(
        structure=name,
        build_ns=build_ns,
        query_ns=query_ns,
        update_ns=update_ns,
        num_queries=len(queries),
        num_updates=len(updates),
        query_checksum=sum(answers),
        final_sum=final_sum
    )

    return result, answers


def run_benchmark(
    values: list[int],
    workload: list[Operation]
) -> list[BenchmarkResult]:
    """
    Compare Naive Array, Fenwick Tree, and Segment Tree.

    This benchmark requires a separated workload with
    all queries appearing before the first update.

    Every structure receives the same initial dataset
    and logically equivalent point updates.
    """
    if not values:
        raise ValueError("Values must not be empty")

    queries = []
    assignment_updates = []
    additive_updates = []

    update_started = False

    # Prepare operation arguments outside the timed sections.
    for op in workload:

        if isinstance(op, Query):

            # Reject mixed workloads rather than silently
            # changing their original execution order.
            if update_started:
                raise ValueError(
                    "Benchmark requires queries before updates"
                )

            queries.append((op.l, op.r))

        elif isinstance(op, Update):
            update_started = True

            assignment_updates.append((op.i, op.val))
            additive_updates.append((op.i, op.delta))

        else:
            raise ValueError("Unsupported operation")

    results = []
    reference_answers = None
    reference_final_sum = None

    for name in ("Naive", "Fenwick", "Segment"):

        # Fenwick uses additive updates, while the other
        # structures use direct value replacement.
        updates = (
            additive_updates
            if name == "Fenwick"
            else assignment_updates
        )

        result, answers = _benchmark_structure(
            name,
            values,
            queries,
            updates
        )

        # Use the simple implementation as the baseline
        # for correctness checks outside the timed sections.
        if reference_answers is None:
            reference_answers = answers
            reference_final_sum = result.final_sum

        else:
            if answers != reference_answers:
                raise RuntimeError(
                    f"Query results differ for {name}"
                )

            if result.final_sum != reference_final_sum:
                raise RuntimeError(
                    f"Final sum differs for {name}"
                )

        results.append(result)

    return results


def main() -> None:
    """
    Run the benchmark from the command line.

    Default parameters match the assignment requirements.
    """
    parser = argparse.ArgumentParser(
        description="Compare range sum data structures."
    )

    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--queries", type=int, default=10_000)
    parser.add_argument("--updates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None, help="Optional destination path for the results CSV.")

    args = parser.parse_args()

    # Keep experiment configuration in one place so the
    # exported metadata matches the actual generated inputs.
    metadata = BenchmarkMetadata(
        dataset_size=args.size,
        dataset_seed=args.seed,
        workload_seed=args.seed + 1,
        max_range_length=args.size
    )

    values = generate_dataset(
        size=metadata.dataset_size,
        distribution=metadata.distribution,
        min_value=metadata.min_value,
        max_value=metadata.max_value,
        seed=metadata.dataset_seed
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
        mixed=metadata.mixed
    )

    

    results = run_benchmark(values, workload)

    print("\nDATA STRUCTURE BENCHMARK")
    print("-" * 65)
    print(f"Dataset size: {args.size:,}")
    print(f"Queries:      {args.queries:,}")
    print(f"Updates:      {args.updates:,}")
    print(f"Dataset seed: {args.seed}")
    print(f"Workload seed: {args.seed + 1}")
    print("-" * 65)

    print(
        f"{'Structure':<15}"
        f"{'Build (ms)':>15}"
        f"{'Query (ms)':>15}"
        f"{'Update (ms)':>15}"
    )

    for result in results:

        # Convert nanoseconds to milliseconds for display.
        print(
            f"{result.structure:<15}"
            f"{result.build_ns / 1_000_000:>15.3f}"
            f"{result.query_ns / 1_000_000:>15.3f}"
            f"{result.update_ns / 1_000_000:>15.3f}"
        )

    print("-" * 65)
    print("Correctness verification: PASSED")

# Export only after benchmarking and correctness verification
    # have completed, keeping file I/O outside the timed sections.
    output_path = export_results(
        results,
        metadata,
        args.output
    )

    print(f"Results saved to: {output_path}")


# Importing this module must not execute a benchmark.
if __name__ == "__main__":
    main()

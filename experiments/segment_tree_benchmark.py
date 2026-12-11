
"""
Performance comparison of recursive and iterative segment trees.

Measures construction, range sum queries, and point updates
under identical datasets and workloads.

Multiple repetitions are used to calculate median execution
times and relative speedups.
"""

import argparse

from pathlib import Path
from statistics import median
from time import perf_counter_ns

from src.segment_tree import SegmentTree
from src.iterative_segment_tree import IterativeSegmentTree

from experiments.benchmark import BenchmarkResult
from experiments.dataset_generator import generate_dataset
from experiments.workload_generator import (
    Query,
    Update,
    generate_workload
)
from experiments.result_exporter import (
    BenchmarkMetadata,
    export_results
)


STRUCTURES = {
    "Recursive": SegmentTree,
    "Iterative": IterativeSegmentTree
}


def benchmark_structure(
    name: str,
    values: list[int],
    queries: list[tuple[int, int]],
    updates: list[tuple[int, int]]
) -> tuple[BenchmarkResult, list[int], object]:
    """
    Measure construction, queries, and updates separately.

    Dataset generation and correctness verification are
    excluded from the measured execution times.
    """

    tree_class = STRUCTURES[name]

    # Measure tree construction.
    start = perf_counter_ns()

    tree = tree_class(values, "sum")

    build_ns = perf_counter_ns() - start

    # Resolve bound methods before timing.
    query_method = tree.query
    update_method = tree.update

    # Measure the complete batch of range queries.
    start = perf_counter_ns()

    answers = [
        query_method(l, r)
        for l, r in queries
    ]

    query_ns = perf_counter_ns() - start

    # Measure the complete batch of point updates.
    start = perf_counter_ns()

    for i, value in updates:
        update_method(i, value)

    update_ns = perf_counter_ns() - start

    # Calculate correctness information outside timing.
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

    return result, answers, tree


def verify_correctness(
    results: dict,
    expected_values: list[int],
    updated_indices: set[int]
) -> None:
    """
    Verify query results and the final updated state.

    All checks are performed outside timed sections.
    """

    recursive_result, recursive_answers, recursive = (
        results["Recursive"]
    )

    iterative_result, iterative_answers, iterative = (
        results["Iterative"]
    )

    # Compare every individual query answer.
    if recursive_answers != iterative_answers:
        raise RuntimeError("Query results differ")

    expected_sum = sum(expected_values)

    if recursive_result.final_sum != expected_sum:
        raise RuntimeError("Incorrect recursive final sum")

    if iterative_result.final_sum != expected_sum:
        raise RuntimeError("Incorrect iterative final sum")

    # Verify the final value at every updated position.
    for index in updated_indices:

        expected = expected_values[index - 1]

        if recursive.query(index, index) != expected:
            raise RuntimeError(
                f"Incorrect recursive update at {index}"
            )

        if iterative.query(index, index) != expected:
            raise RuntimeError(
                f"Incorrect iterative update at {index}"
            )


def print_summary(
    measurements: dict[str, list[BenchmarkResult]]
) -> None:
    """
    Display median execution times and relative speedups.
    """

    medians = {}

    for name, results in measurements.items():

        medians[name] = (
            median(r.build_ns for r in results),
            median(r.query_ns for r in results),
            median(r.update_ns for r in results)
        )

    print("\nMEDIAN PERFORMANCE")
    print("-" * 70)

    print(
        f"{'Structure':<16}"
        f"{'Build (ms)':>18}"
        f"{'Query (ms)':>18}"
        f"{'Update (ms)':>18}"
    )

    for name, times in medians.items():

        print(
            f"{name:<16}"
            f"{times[0] / 1_000_000:>18.3f}"
            f"{times[1] / 1_000_000:>18.3f}"
            f"{times[2] / 1_000_000:>18.3f}"
        )

    print("-" * 70)

    print("\nSPEEDUP: RECURSIVE / ITERATIVE")
    print("-" * 70)

    operations = ("Build", "Query", "Update")

    for i, operation in enumerate(operations):

        recursive_ns = medians["Recursive"][i]
        iterative_ns = medians["Iterative"][i]

        if iterative_ns <= 0:
            print(f"{operation:<16} N/A")
            continue

        speedup = recursive_ns / iterative_ns

        reduction = (
            1 - iterative_ns / recursive_ns
        ) * 100 if recursive_ns > 0 else 0

        print(
            f"{operation:<16}"
            f"{speedup:>10.2f}x"
            f"{reduction:>15.2f}% time reduction"
        )

    print("-" * 70)


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Compare recursive and iterative segment trees."
        )
    )

    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--queries", type=int, default=10_000)
    parser.add_argument("--updates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=5)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/segment_tree_comparison")
    )

    args = parser.parse_args()

    if min(
        args.size,
        args.queries,
        args.updates,
        args.repetitions
    ) <= 0:
        parser.error("Sizes and counts must be positive")

    metadata = BenchmarkMetadata(
        dataset_size=args.size,
        dataset_seed=args.seed,
        workload_seed=args.seed + 1,
        max_range_length=args.size
    )

    # Generate the dataset only once.
    values = generate_dataset(
        size=metadata.dataset_size,
        distribution=metadata.distribution,
        min_value=metadata.min_value,
        max_value=metadata.max_value,
        seed=metadata.dataset_seed
    )

    # Generate identical query and update workloads.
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

    queries = [
        (op.l, op.r)
        for op in workload
        if isinstance(op, Query)
    ]

    updates = [
        (op.i, op.val)
        for op in workload
        if isinstance(op, Update)
    ]

    # Calculate the expected final state independently.
    expected_values = values.copy()
    updated_indices = set()

    for index, value in updates:
        expected_values[index - 1] = value
        updated_indices.add(index)

    measurements = {
        "Recursive": [],
        "Iterative": []
    }

    print("\nSEGMENT TREE OPTIMIZATION BENCHMARK")
    print("-" * 70)
    print(f"Dataset size:  {args.size:,}")
    print(f"Queries:       {args.queries:,}")
    print(f"Updates:       {args.updates:,}")
    print(f"Repetitions:   {args.repetitions}")
    print(f"Dataset seed:  {args.seed}")
    print(f"Workload seed: {args.seed + 1}")
    print("-" * 70)

    for repetition in range(1, args.repetitions + 1):

        print(
            f"\nRepetition {repetition}/{args.repetitions}"
        )

        # Alternate execution order to reduce order bias.
        order = (
            ("Recursive", "Iterative")
            if repetition % 2 == 1
            else ("Iterative", "Recursive")
        )

        results = {}

        for name in order:

            results[name] = benchmark_structure(
                name,
                values,
                queries,
                updates
            )

            result = results[name][0]

            print(
                f"{name:<12} | "
                f"Build: {result.build_ns / 1_000_000:9.3f} ms | "
                f"Query: {result.query_ns / 1_000_000:9.3f} ms | "
                f"Update: {result.update_ns / 1_000_000:9.3f} ms"
            )

        verify_correctness(
            results,
            expected_values,
            updated_indices
        )

        print("Correctness verification: PASSED")

        batch = []

        for name in ("Recursive", "Iterative"):

            result = results[name][0]

            measurements[name].append(result)
            batch.append(result)

        # Export raw measurements for every repetition.
        output_path = export_results(
            batch,
            metadata,
            args.output_dir / f"run_{repetition:02d}.csv"
        )

        print(f"Results saved to: {output_path}")

        # Release both trees before the next repetition.
        del results

    print_summary(measurements)


if __name__ == "__main__":
    main()

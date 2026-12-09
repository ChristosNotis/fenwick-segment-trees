"""
Tests for the benchmarking engine.

Verify operation counts, correctness checks,
workload ordering, and measurement validity.
"""

import pytest

from experiments.benchmark import run_benchmark
from experiments.workload_generator import (
    Query,
    Update,
    generate_workload
)


def test_known_workload() -> None:
    """Verify measurements using a known sequence of operations."""
    values = [1, 3, 5, 7, 9]

    workload = [
        Query(2, 4),
        Query(1, 3),
        Update(3, 10, 5),
        Update(3, 2, -8)
    ]

    results = run_benchmark(values, workload)

    assert len(results) == 3

    assert {result.structure for result in results} == {
        "Naive", "Fenwick", "Segment"
    }

    for result in results:
        assert result.num_queries == 2
        assert result.num_updates == 2

        # The two original query answers are 15 and 9.
        assert result.query_checksum == 24

        # The final logical dataset is [1, 3, 2, 7, 9].
        assert result.final_sum == 22

        # Timing tests must not depend on hardware speed.
        assert result.build_ns >= 0
        assert result.query_ns >= 0
        assert result.update_ns >= 0

    # Benchmarking must preserve the original dataset.
    assert values == [1, 3, 5, 7, 9]


def test_generated_workload() -> None:
    """Verify integration with the workload generator."""
    values = list(range(100))

    workload = generate_workload(
        values,
        num_queries=100,
        num_updates=100,
        mixed=False
    )

    results = run_benchmark(values, workload)

    for result in results:
        assert result.num_queries == 100
        assert result.num_updates == 100

    assert len({
        result.final_sum for result in results
    }) == 1


def test_empty_workload() -> None:
    """Allow construction-only benchmarks."""
    results = run_benchmark([1, 3, 5], [])

    for result in results:
        assert result.num_queries == 0
        assert result.num_updates == 0
        assert result.query_checksum == 0
        assert result.final_sum == 9


def test_mixed_workload() -> None:
    """Reject workloads that violate separated execution order."""
    workload = [
        Update(1, 10, 9),
        Query(1, 3)
    ]

    with pytest.raises(ValueError):
        run_benchmark([1, 3, 5], workload)


def test_inconsistent_delta() -> None:
    """Detect an update that produces inconsistent results."""
    workload = [
        # The correct delta should be 9, not 0.
        Update(1, 10, 0)
    ]

    with pytest.raises(RuntimeError):
        run_benchmark([1, 3, 5], workload)


def test_empty_dataset() -> None:
    """Reject benchmarks without initial data."""
    with pytest.raises(ValueError):
        run_benchmark([], [])

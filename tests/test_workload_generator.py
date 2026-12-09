"""
Tests for reproducible workload generation.

Verify operation counts, valid query intervals,
update semantics, reproducibility, and input validation.
"""

import random

import pytest

from experiments.workload_generator import (
    Query,
    Update,
    generate_workload
)


@pytest.mark.parametrize(
    "num_queries, num_updates",
    [(100, 100), (90, 10), (100, 0), (0, 100), (0, 0)]
)
def test_operation_counts(
    num_queries: int,
    num_updates: int
) -> None:
    """Verify exact operation counts for different workloads."""
    workload = generate_workload(
        [1, 3, 5, 7, 9],
        num_queries=num_queries,
        num_updates=num_updates
    )

    queries = sum(isinstance(op, Query) for op in workload)
    updates = sum(isinstance(op, Update) for op in workload)

    assert queries == num_queries
    assert updates == num_updates
    assert len(workload) == num_queries + num_updates


def test_query_bounds() -> None:
    """Every query must stay inside the dataset."""
    values = list(range(100))

    workload = generate_workload(
        values,
        num_queries=1000,
        num_updates=0
    )

    for op in workload:
        assert isinstance(op, Query)
        assert 1 <= op.l <= op.r <= len(values)


def test_query_length_bounds() -> None:
    """Verify that query lengths respect the configured limits."""
    workload = generate_workload(
        [0] * 100,
        num_queries=1000,
        num_updates=0,
        min_range_length=10,
        max_range_length=20
    )

    for op in workload:
        assert 10 <= op.r - op.l + 1 <= 20


def test_update_bounds() -> None:
    """Update positions and replacement values must be valid."""
    workload = generate_workload(
        [0] * 100,
        num_queries=0,
        num_updates=1000,
        min_value=-50,
        max_value=50
    )

    for op in workload:
        assert isinstance(op, Update)
        assert 1 <= op.i <= 100
        assert -50 <= op.val <= 50


def test_update_delta() -> None:
    """Every delta must match the current reference state."""
    values = [1, 3, 5, 7, 9]
    reference = values.copy()

    workload = generate_workload(
        values,
        num_queries=100,
        num_updates=500
    )

    for op in workload:
        if isinstance(op, Update):

            # Repeated updates must use the latest value.
            expected_delta = op.val - reference[op.i - 1]

            assert op.delta == expected_delta

            reference[op.i - 1] = op.val


def test_reproducibility() -> None:
    """Identical configurations must produce identical workloads."""
    values = [1, 3, 5, 7, 9]

    first = generate_workload(values, 100, 100, seed=42)
    second = generate_workload(values, 100, 100, seed=42)

    assert first == second


def test_different_seeds() -> None:
    """Different seeds should produce different workloads."""
    values = [1, 3, 5, 7, 9]

    first = generate_workload(values, 100, 100, seed=42)
    second = generate_workload(values, 100, 100, seed=123)

    assert first != second


def test_input_independence() -> None:
    """Workload generation must not modify the original dataset."""
    values = [1, 3, 5, 7, 9]

    generate_workload(values, 100, 100)

    assert values == [1, 3, 5, 7, 9]


def test_global_random_state() -> None:
    """Workload generation must preserve global random state."""
    state_before = random.getstate()

    generate_workload([1, 3, 5], 100, 100)

    assert random.getstate() == state_before


def test_separated_operations() -> None:
    """Non-mixed workloads must contain all queries first."""
    workload = generate_workload(
        [1, 3, 5],
        num_queries=100,
        num_updates=50,
        mixed=False
    )

    assert all(
        isinstance(op, Query)
        for op in workload[:100]
    )

    assert all(
        isinstance(op, Update)
        for op in workload[100:]
    )


def test_single_element_dataset() -> None:
    """Every operation must use position 1 for a singleton."""
    workload = generate_workload([5], 100, 100)

    for op in workload:
        if isinstance(op, Query):
            assert op.l == op.r == 1
        else:
            assert op.i == 1


def test_empty_dataset() -> None:
    """Reject an empty initial dataset."""
    with pytest.raises(ValueError):
        generate_workload([])


@pytest.mark.parametrize(
    "num_queries, num_updates",
    [(-1, 10), (10, -1)]
)
def test_invalid_operation_counts(
    num_queries: int,
    num_updates: int
) -> None:
    """Reject negative operation counts."""
    with pytest.raises(ValueError):
        generate_workload(
            [1, 2, 3],
            num_queries=num_queries,
            num_updates=num_updates
        )


def test_invalid_value_bounds() -> None:
    """Reject reversed replacement value bounds."""
    with pytest.raises(ValueError):
        generate_workload(
            [1, 2, 3],
            min_value=100,
            max_value=10
        )


@pytest.mark.parametrize(
    "min_length, max_length",
    [(0, 5), (4, 2), (1, 6)]
)
def test_invalid_range_lengths(
    min_length: int,
    max_length: int
) -> None:
    """Reject invalid query length configurations."""
    with pytest.raises(ValueError):
        generate_workload(
            [1, 2, 3, 4, 5],
            min_range_length=min_length,
            max_range_length=max_length
        )


def test_required_workload_size() -> None:
    """Verify workload generation at the assignment scale."""
    values = [0] * 100_000

    workload = generate_workload(values)

    assert len(workload) == 20_000

    assert sum(
        isinstance(op, Query) for op in workload
    ) == 10_000

    assert sum(
        isinstance(op, Update) for op in workload
    ) == 10_000

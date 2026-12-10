"""
Tests for linear-time Fenwick Tree construction.

Verify equivalence with the original construction method,
range query correctness, update compatibility, and
preservation of the input dataset.
"""

import random

import pytest

from src.fenwick_tree import FenwickTree


@pytest.mark.parametrize(
    "values",
    [
        [5],
        [1, 3, 5, 7, 9],
        [-5, 3, -10, 7],
        [0, 0, 0, 0, 0],
        list(range(1, 17))
    ]
)
def test_build_equivalence(values: list[int]) -> None:
    """
    Verify that linear and original construction
    methods produce identical internal trees.
    """
    original = FenwickTree(len(values))

    for i, value in enumerate(values, start=1):
        original.update(i, value)

    optimized = FenwickTree.from_values(values)

    assert optimized.size == original.size

    # Compare every internal node, not only the final sum.
    assert optimized.tree == original.tree


@pytest.mark.parametrize("seed", [42, 123])
def test_randomized_queries(seed: int) -> None:
    """
    Verify prefix and range sums on randomly generated
    datasets against an independent reference list.
    """
    rng = random.Random(seed)

    values = [
        rng.randint(-1000, 1000)
        for _ in range(100)
    ]

    fenwick = FenwickTree.from_values(values)

    # Include position zero to verify the empty prefix.
    for i in range(len(values) + 1):
        assert fenwick.prefix_sum(i) == sum(values[:i])

    # Verify randomly selected inclusive query intervals.
    for _ in range(1000):
        l = rng.randint(1, len(values))
        r = rng.randint(l, len(values))

        expected = sum(values[l - 1:r])

        assert fenwick.range_sum(l, r) == expected


def test_updates_after_linear_build() -> None:
    """
    Verify that the optimized construction remains
    compatible with the original point update method.
    """
    fenwick = FenwickTree.from_values([1, 3, 5, 7, 9])

    # Increase position 3 from 5 to 10.
    fenwick.update(3, 5)

    assert fenwick.range_sum(1, 5) == 30
    assert fenwick.range_sum(2, 4) == 20

    # Decrease position 1 from 1 to -3.
    fenwick.update(1, -4)

    assert fenwick.range_sum(1, 1) == -3
    assert fenwick.range_sum(1, 5) == 26


def test_input_independence() -> None:
    """
    Verify that the constructed tree and original
    dataset remain independent after construction.
    """
    values = [1, 3, 5, 7, 9]

    fenwick = FenwickTree.from_values(values)

    fenwick.update(3, 5)

    # Tree updates must not modify the source list.
    assert values == [1, 3, 5, 7, 9]

    values[0] = 100

    # Changes to the source list must not affect the tree.
    assert fenwick.range_sum(1, 1) == 1


def test_empty_values() -> None:
    """Reject construction from an empty dataset."""
    with pytest.raises(ValueError):
        FenwickTree.from_values([])

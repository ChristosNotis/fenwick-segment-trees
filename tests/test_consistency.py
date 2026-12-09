"""
Cross-implementation correctness tests.

Compare Fenwick Tree, Segment Tree, and Naive Array
under identical sequences of point updates and range queries.
"""

import random
import pytest

from src.fenwick_tree import FenwickTree
from src.segment_tree import SegmentTree
from src.naive import NaiveArray


@pytest.mark.parametrize("seed", [42, 123, 2026])
@pytest.mark.parametrize("size", [1, 5, 100])
def test_cross_implementation_consistency(
    seed: int,
    size: int
) -> None:
    """
    Verify that all structures produce consistent results
    across different dataset sizes and random seeds.

    Each scenario performs 500 point updates and
    500 range queries on identical logical data.
    """
    rng = random.Random(seed)

    # Generate a shared dataset containing positive,
    # negative, and potentially zero values.
    values = [
        rng.randint(-100, 100)
        for _ in range(size)
    ]

    # Keep an independent list as the reference state.
    reference = values.copy()

    # Initialize the baseline implementations.
    naive_sum = NaiveArray(values, "sum")
    naive_min = NaiveArray(values, "min")

    # Initialize both Segment Tree configurations.
    segment_sum = SegmentTree(values, "sum")
    segment_min = SegmentTree(values, "min")

    # The Fenwick Tree starts with zero values.
    fenwick = FenwickTree(size)

    for i, value in enumerate(values, start=1):
        fenwick.update(i, value)

    for _ in range(500):

        # Generate a point assignment.
        i = rng.randint(1, size)
        val = rng.randint(-100, 100)

        # Convert assignment semantics into additive
        # update semantics for the Fenwick Tree.
        delta = val - reference[i - 1]

        reference[i - 1] = val

        # Apply the same logical update to every structure.
        fenwick.update(i, delta)

        segment_sum.update(i, val)
        segment_min.update(i, val)

        naive_sum.update(i, val)
        naive_min.update(i, val)

        # Generate a valid inclusive query interval.
        l = rng.randint(1, size)
        r = rng.randint(l, size)

        # Calculate the expected results independently.
        expected_sum = sum(reference[l - 1:r])
        expected_min = min(reference[l - 1:r])

        # Verify consistency across all sum implementations.
        assert fenwick.range_sum(l, r) == expected_sum
        assert segment_sum.query(l, r) == expected_sum
        assert naive_sum.query(l, r) == expected_sum

        # The standard Fenwick Tree does not support
        # arbitrary range minimum queries.
        assert segment_min.query(l, r) == expected_min
        assert naive_min.query(l, r) == expected_min

    # Check every position after all updates to detect
    # inconsistencies that random range queries may miss.
    for i, value in enumerate(reference, start=1):
        assert fenwick.range_sum(i, i) == value
        assert segment_sum.query(i, i) == value
        assert segment_min.query(i, i) == value
        assert naive_sum.query(i, i) == value
        assert naive_min.query(i, i) == value

import random
import pytest

from src.segment_tree import SegmentTree


def test_sum_tree_build():
    segment = SegmentTree([1, 3, 5, 7, 9], "sum")

    assert segment.size == 5
    # The root covers [1, 5] and its children cover [1, 3] and [4, 5].
    assert segment.tree[1] == 25
    assert segment.tree[2] == 9
    assert segment.tree[3] == 16


def test_min_tree_build():
    segment = SegmentTree([1, 3, 5, 7, 9], "min")

    # The right child covers positions 4 and 5, with values 7 and 9.
    assert segment.tree[1] == 1
    assert segment.tree[2] == 1
    assert segment.tree[3] == 7


def test_single_element():
    segment = SegmentTree([10])

    # With one position, the root is also a leaf.
    assert segment.tree[1] == 10


def test_negative_values():
    segment = SegmentTree([-5, 3, -10, 7], "min")

    assert segment.tree[1] == -10


def test_empty_array():
    with pytest.raises(ValueError):
        SegmentTree([])


def test_invalid_operation():
    with pytest.raises(ValueError):
        SegmentTree([1, 2, 3], "invalid")

def test_sum_query():
    segment = SegmentTree([1, 3, 5, 7, 9], "sum")

    # [2, 4] crosses the root's midpoint at 3 and needs both children.
    assert segment.query(2, 4) == 15
    # These intervals match the left child and the root respectively.
    assert segment.query(1, 3) == 9
    assert segment.query(1, 5) == 25


def test_min_query():
    segment = SegmentTree([1, 3, 5, 7, 9], "min")

    assert segment.query(1, 5) == 1
    assert segment.query(2, 4) == 3
    # [4, 5] lies entirely in the right subtree.
    assert segment.query(4, 5) == 7


def test_single_element_query():
    segment = SegmentTree([1, 3, 5, 7, 9])

    # Query the first, interior, and last leaves to check 1-based positions.
    assert segment.query(1, 1) == 1
    assert segment.query(3, 3) == 5
    assert segment.query(5, 5) == 9


def test_negative_sum_query():
    segment = SegmentTree([-5, 3, -10, 7], "sum")

    assert segment.query(1, 4) == -5
    assert segment.query(2, 3) == -7


def test_negative_min_query():
    segment = SegmentTree([-5, 3, -10, 7], "min")

    assert segment.query(1, 4) == -10
    assert segment.query(1, 2) == -5
    # The positive result checks that the query ignores smaller values elsewhere.
    assert segment.query(4, 4) == 7


def test_invalid_query():
    segment = SegmentTree([1, 3, 5, 7, 9])

    with pytest.raises(IndexError):
        segment.query(0, 3)

    with pytest.raises(IndexError):
        segment.query(2, 6)

    with pytest.raises(IndexError):
        segment.query(4, 2)

def test_sum_update():
    segment = SegmentTree([1, 3, 5, 7, 9], "sum")

    segment.update(3, 10)  # Replace 5 with 10 at position 3.

    assert segment.query(1, 5) == 30
    assert segment.query(2, 4) == 20
    assert segment.query(3, 3) == 10


def test_min_update():
    segment = SegmentTree([1, 3, 5, 7, 9], "min")

    segment.update(1, 20)

    assert segment.query(1, 5) == 3  # The old minimum was at position 1.

    segment.update(4, -10)

    assert segment.query(1, 5) == -10


def test_multiple_updates():
    segment = SegmentTree([1, 3, 5, 7, 9])

    segment.update(1, 10)
    segment.update(5, 20)
    segment.update(3, 0)

    assert segment.query(1, 5) == 40


def test_single_element_update():
    segment = SegmentTree([5])

    segment.update(1, 15)

    assert segment.query(1, 1) == 15


def test_negative_update():
    segment = SegmentTree([1, 3, 5, 7, 9])

    segment.update(3, -5)

    assert segment.query(1, 5) == 15
    assert segment.query(3, 3) == -5


def test_invalid_update():
    segment = SegmentTree([1, 3, 5, 7, 9])

    with pytest.raises(IndexError):
        segment.update(0, 10)

    with pytest.raises(IndexError):
        segment.update(6, 10)

@pytest.mark.parametrize("operation", ["sum", "min"])  # Run once for each operation.
def test_randomized_operations(operation):
    rng = random.Random(42)  # Reproduce the same random sequence on each run.
    size = 100

    # Keep a plain list as the reference for updates and query results.
    arr = [rng.randint(-100, 100) for _ in range(size)]
    segment = SegmentTree(arr, operation)

    for _ in range(1000):

        if rng.random() < 0.5:  # Updates and queries are equally likely.
            # Point update
            i = rng.randint(1, size)
            val = rng.randint(-100, 100)

            arr[i - 1] = val  # Tree position i is at list index i - 1.
            segment.update(i, val)

        else:
            # Range query
            l = rng.randint(1, size)
            r = rng.randint(l, size)

            # The slice covers list indices l - 1 through r - 1, including both ends.
            if operation == "sum":
                expected = sum(arr[l - 1:r])
            else:
                expected = min(arr[l - 1:r])

            actual = segment.query(l, r)

            assert actual == expected

@pytest.mark.parametrize("operation", ["sum", "min"])
def test_all_possible_ranges(operation):
    arr = [1, 3, 5, 7, 9]
    segment = SegmentTree(arr, operation)

    for l in range(1, len(arr) + 1):
        for r in range(l, len(arr) + 1):  # The +1 lets r reach len(arr).

            if operation == "sum":
                expected = sum(arr[l - 1:r])
            else:
                expected = min(arr[l - 1:r])

            assert segment.query(l, r) == expected

@pytest.mark.parametrize("operation", ["sum", "min"])
def test_rebuild(operation):
    segment = SegmentTree([1, 3, 5, 7, 9], operation)

    new_values = [10, -5, 20]
    segment.build(new_values)  # Rebuild with the same operation.

    assert segment.size == 3

    if operation == "sum":
        assert segment.query(1, 3) == 25
    else:
        assert segment.query(1, 3) == -5

    assert segment.query(2, 2) == -5

    with pytest.raises(IndexError):
        segment.query(1, 5)  # Position 5 is outside the new range.

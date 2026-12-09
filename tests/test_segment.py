import pytest

from src.segment_tree import SegmentTree


def test_sum_tree_build():
    segment = SegmentTree([1, 3, 5, 7, 9], "sum")

    assert segment.size == 5
    assert segment.tree[1] == 25
    assert segment.tree[2] == 9
    assert segment.tree[3] == 16


def test_min_tree_build():
    segment = SegmentTree([1, 3, 5, 7, 9], "min")

    assert segment.tree[1] == 1
    assert segment.tree[2] == 1
    assert segment.tree[3] == 7


def test_single_element():
    segment = SegmentTree([10])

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

    assert segment.query(2, 4) == 15
    assert segment.query(1, 3) == 9
    assert segment.query(1, 5) == 25


def test_min_query():
    segment = SegmentTree([1, 3, 5, 7, 9], "min")

    assert segment.query(1, 5) == 1
    assert segment.query(2, 4) == 3
    assert segment.query(4, 5) == 7


def test_single_element_query():
    segment = SegmentTree([1, 3, 5, 7, 9])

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
    assert segment.query(4, 4) == 7


def test_invalid_query():
    segment = SegmentTree([1, 3, 5, 7, 9])

    with pytest.raises(IndexError):
        segment.query(0, 3)

    with pytest.raises(IndexError):
        segment.query(2, 6)

    with pytest.raises(IndexError):
        segment.query(4, 2)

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
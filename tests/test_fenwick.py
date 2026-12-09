from src.fenwick_tree import FenwickTree


def test_initialization():
    fenwick = FenwickTree(5)

    assert fenwick.size == 5
    assert fenwick.tree == [0, 0, 0, 0, 0, 0]

def test_update():
    fenwick = FenwickTree(8)

    fenwick.update(3, 5)

    assert fenwick.tree == [0, 0, 0, 5, 5, 0, 0, 0, 5]


def test_multiple_updates():
    fenwick = FenwickTree(5)

    fenwick.update(1, 1)
    fenwick.update(2, 3)
    fenwick.update(3, 5)
    fenwick.update(4, 7)
    fenwick.update(5, 9)

    assert fenwick.tree == [0, 1, 4, 5, 16, 9]


def test_negative_update():
    fenwick = FenwickTree(5)

    fenwick.update(3, 10)
    fenwick.update(3, -4)

    assert fenwick.tree == [0, 0, 0, 6, 6, 0]

def test_prefix_sum():
    fenwick = FenwickTree(5)

    for i, value in enumerate([1, 3, 5, 7, 9], start=1):
        fenwick.update(i, value)

    assert fenwick.prefix_sum(1) == 1
    assert fenwick.prefix_sum(2) == 4
    assert fenwick.prefix_sum(3) == 9
    assert fenwick.prefix_sum(4) == 16
    assert fenwick.prefix_sum(5) == 25


def test_prefix_sum_after_update():
    fenwick = FenwickTree(5)

    for i, value in enumerate([1, 3, 5, 7, 9], start=1):
        fenwick.update(i, value)

    fenwick.update(3, 5)

    assert fenwick.prefix_sum(3) == 14
    assert fenwick.prefix_sum(5) == 30


def test_prefix_sum_zero():
    fenwick = FenwickTree(5)

    fenwick.update(1, 10)

    assert fenwick.prefix_sum(0) == 0

def test_range_sum():
    fenwick = FenwickTree(5)

    for i, value in enumerate([1, 3, 5, 7, 9], start=1):
        fenwick.update(i, value)

    assert fenwick.range_sum(2, 4) == 15
    assert fenwick.range_sum(1, 3) == 9
    assert fenwick.range_sum(1, 5) == 25


def test_range_sum_single_element():
    fenwick = FenwickTree(5)

    for i, value in enumerate([1, 3, 5, 7, 9], start=1):
        fenwick.update(i, value)

    assert fenwick.range_sum(3, 3) == 5


def test_range_sum_after_update():
    fenwick = FenwickTree(5)

    for i, value in enumerate([1, 3, 5, 7, 9], start=1):
        fenwick.update(i, value)

    fenwick.update(3, 5)

    assert fenwick.range_sum(2, 4) == 20
    assert fenwick.range_sum(1, 5) == 30
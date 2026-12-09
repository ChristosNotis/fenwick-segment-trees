from src.fenwick_tree import FenwickTree
import random
import pytest


def test_initialization():
    fenwick = FenwickTree(5)

    assert fenwick.size == 5
    assert fenwick.tree == [0, 0, 0, 0, 0, 0]  # Five values plus index 0.

def test_update():
    fenwick = FenwickTree(8)

    fenwick.update(3, 5)

    # Position 3 belongs to the blocks ending at 3, 4, and 8.
    assert fenwick.tree == [0, 0, 0, 5, 5, 0, 0, 0, 5]


def test_multiple_updates():
    fenwick = FenwickTree(5)

    fenwick.update(1, 1)
    fenwick.update(2, 3)
    fenwick.update(3, 5)
    fenwick.update(4, 7)
    fenwick.update(5, 9)

    assert fenwick.tree == [0, 1, 4, 5, 16, 9]  # tree[4] stores 1 + 3 + 5 + 7.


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

    assert fenwick.prefix_sum(0) == 0  # The prefix stays empty after an update.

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
def test_randomized_operations():
    # A fixed seed makes the same sequence of operations reproducible.
    rng = random.Random(42)
    size = 100

    arr = [rng.randint(-100, 100) for _ in range(size)]
    fenwick = FenwickTree(size)

    # Use the plain list as a reference and give both structures the same values.
    for i, value in enumerate(arr, start=1):
        fenwick.update(i, value)

    for _ in range(1000):

        if rng.random() < 0.5:
            i = rng.randint(1, size)
            delta = rng.randint(-50, 50)

            arr[i - 1] += delta  # Tree position i is at list index i - 1.
            fenwick.update(i, delta)

        else:
            l = rng.randint(1, size)
            r = rng.randint(l, size)

            expected = sum(arr[l - 1:r])  # Tree position r is at list index r - 1.
            actual = fenwick.range_sum(l, r)

            assert actual == expected

def test_single_element_tree():
    fenwick = FenwickTree(1)

    fenwick.update(1, 10)

    assert fenwick.prefix_sum(1) == 10
    assert fenwick.range_sum(1, 1) == 10

    fenwick.update(1, -10)

    assert fenwick.range_sum(1, 1) == 0


def test_invalid_size():
    with pytest.raises(ValueError):
        FenwickTree(0)

    with pytest.raises(ValueError):
        FenwickTree(-5)


def test_invalid_update():
    fenwick = FenwickTree(5)

    with pytest.raises(IndexError):
        fenwick.update(0, 10)

    with pytest.raises(IndexError):
        fenwick.update(6, 10)


def test_invalid_prefix_sum():
    fenwick = FenwickTree(5)

    with pytest.raises(IndexError):
        fenwick.prefix_sum(-1)

    with pytest.raises(IndexError):
        fenwick.prefix_sum(6)


def test_invalid_range():
    fenwick = FenwickTree(5)

    with pytest.raises(IndexError):
        fenwick.range_sum(0, 3)

    with pytest.raises(IndexError):
        fenwick.range_sum(2, 6)

    with pytest.raises(IndexError):
        fenwick.range_sum(4, 2)

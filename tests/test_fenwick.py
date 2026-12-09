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

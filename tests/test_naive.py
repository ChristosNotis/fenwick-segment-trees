import pytest

from src.naive import NaiveArray


def test_initialization():
    """Check that the array stores the supplied values."""
    naive = NaiveArray([1, 3, 5, 7, 9])

    assert naive.size == 5
    assert naive.values == [1, 3, 5, 7, 9]


def test_sum_query():
    """Verify the range sums required by the assignment."""
    naive = NaiveArray([1, 3, 5, 7, 9], "sum")

    assert naive.query(2, 4) == 15
    assert naive.query(1, 3) == 9
    assert naive.query(1, 5) == 25


def test_min_query():
    """Verify minimum queries over different intervals."""
    naive = NaiveArray([1, 3, 5, 7, 9], "min")

    assert naive.query(1, 5) == 1
    assert naive.query(2, 4) == 3
    assert naive.query(4, 5) == 7


def test_update():
    """Check that updates replace rather than add values."""
    naive = NaiveArray([1, 3, 5, 7, 9])

    naive.update(3, 10)

    assert naive.query(3, 3) == 10
    assert naive.query(1, 5) == 30


def test_input_independence():
    """Ensure updates do not modify the original dataset."""
    values = [1, 3, 5, 7, 9]
    naive = NaiveArray(values)

    naive.update(3, 10)

    # The original dataset must remain unchanged.
    assert values == [1, 3, 5, 7, 9]


@pytest.mark.parametrize("operation", ["sum", "min"])
def test_single_element(operation):
    """Check both operations on the smallest valid array."""
    naive = NaiveArray([5], operation)

    assert naive.query(1, 1) == 5

    naive.update(1, -10)

    assert naive.query(1, 1) == -10


def test_empty_array():
    """Reject an empty initial dataset."""
    with pytest.raises(ValueError):
        NaiveArray([])


def test_invalid_operation():
    """Reject unsupported aggregation operations."""
    with pytest.raises(ValueError):
        NaiveArray([1, 2, 3], "invalid")


def test_invalid_query():
    """Reject out-of-bounds and reversed query intervals."""
    naive = NaiveArray([1, 3, 5, 7, 9])

    with pytest.raises(IndexError):
        naive.query(0, 3)

    with pytest.raises(IndexError):
        naive.query(2, 6)

    with pytest.raises(IndexError):
        naive.query(4, 2)


def test_invalid_update():
    """Reject updates outside the valid 1-based positions."""
    naive = NaiveArray([1, 3, 5, 7, 9])

    with pytest.raises(IndexError):
        naive.update(0, 10)

    with pytest.raises(IndexError):
        naive.update(6, 10)

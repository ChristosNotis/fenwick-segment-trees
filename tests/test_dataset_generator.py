"""
Tests for synthetic dataset generation.

Verify reproducibility, supported distributions,
value bounds, ordering, and input validation.
"""

import random

import pytest

from experiments.dataset_generator import generate_dataset


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "normal", "sorted", "reverse", "constant"]
)
def test_dataset_size(distribution: str) -> None:
    """Every distribution must return the requested size."""
    values = generate_dataset(100, distribution)

    assert len(values) == 100


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "normal", "sorted", "reverse", "constant"]
)
def test_value_bounds(distribution: str) -> None:
    """All generated values must be integers within the bounds."""
    values = generate_dataset(
        size=1000,
        distribution=distribution,
        min_value=-50,
        max_value=50
    )

    assert all(
        isinstance(value, int) and -50 <= value <= 50
        for value in values
    )


def test_reproducibility() -> None:
    """Identical configurations must produce identical datasets."""
    first = generate_dataset(100, seed=42)
    second = generate_dataset(100, seed=42)

    assert first == second


def test_different_seeds() -> None:
    """Different seeds should produce different uniform datasets."""
    first = generate_dataset(100, seed=42)
    second = generate_dataset(100, seed=123)

    assert first != second


def test_sorted_distribution() -> None:
    """Sorted datasets must be in ascending order."""
    values = generate_dataset(100, "sorted")

    assert values == sorted(values)


def test_reverse_distribution() -> None:
    """Reverse datasets must be in descending order."""
    values = generate_dataset(100, "reverse")

    assert values == sorted(values, reverse=True)


def test_constant_distribution() -> None:
    """Every element must equal the midpoint of the bounds."""
    values = generate_dataset(
        100,
        "constant",
        min_value=10,
        max_value=20
    )

    assert values == [15] * 100


def test_same_values_different_order() -> None:
    """Ordering must not change the underlying set of values."""
    uniform = generate_dataset(100, "uniform")
    ascending = generate_dataset(100, "sorted")
    descending = generate_dataset(100, "reverse")

    # Sorting preserves duplicate values as well.
    assert sorted(uniform) == ascending
    assert ascending == descending[::-1]


def test_global_random_state() -> None:
    """Dataset generation must not modify global random state."""
    state_before = random.getstate()

    generate_dataset(100, seed=42)

    assert random.getstate() == state_before


@pytest.mark.parametrize("size", [0, -10])
def test_invalid_size(size: int) -> None:
    """Reject zero and negative dataset sizes."""
    with pytest.raises(ValueError):
        generate_dataset(size)


def test_invalid_bounds() -> None:
    """Reject a minimum value greater than the maximum."""
    with pytest.raises(ValueError):
        generate_dataset(
            100,
            min_value=50,
            max_value=10
        )


def test_invalid_distribution() -> None:
    """Reject unsupported distribution names."""
    with pytest.raises(ValueError):
        generate_dataset(100, "invalid")


def test_required_dataset_size() -> None:
    """Verify generation at the assignment's required scale."""
    values = generate_dataset(100_000)

    assert len(values) == 100_000


@pytest.mark.parametrize(
    "distribution",
    ["uniform", "normal", "sorted", "reverse", "constant"]
)
def test_equal_bounds(distribution: str) -> None:
    """Equal bounds must produce identical values."""
    values = generate_dataset(
        100,
        distribution,
        min_value=7,
        max_value=7
    )

    assert values == [7] * 100

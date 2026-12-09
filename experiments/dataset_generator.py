"""
Synthetic dataset generation for data structure benchmarks.

Provides reproducible integer datasets with different
value distributions and configurable sizes.
"""

import random


def generate_dataset(
    size: int,
    distribution: str = "uniform",
    min_value: int = -1000,
    max_value: int = 1000,
    seed: int = 42
) -> list[int]:
    """
    Generate a reproducible synthetic dataset.

    Parameters:
        size: Number of elements in the dataset.
        distribution: Uniform, normal, sorted, reverse,
            or constant distribution.
        min_value: Minimum allowed integer value.
        max_value: Maximum allowed integer value.
        seed: Seed used to initialize the random generator.

    Returns:
        A list of integers containing exactly size elements.

    Raises:
        ValueError: If the size, value bounds, or
            distribution are invalid.

    Time complexity:
        O(n) for uniform, normal, and constant.
        O(n log n) in the worst case for sorted and reverse.

    Space complexity: O(n).
    """
    if size <= 0:
        raise ValueError("Size must be positive")

    if min_value > max_value:
        raise ValueError("Invalid value bounds")

    supported = ("uniform", "normal", "sorted", "reverse", "constant")

    if distribution not in supported:
        raise ValueError("Unsupported distribution")

    # Use a local random generator so that dataset generation
    # does not modify the global random state.
    rng = random.Random(seed)

    if distribution == "constant":
        # Use the midpoint to produce identical integer values.
        value = (min_value + max_value) // 2

        return [value] * size

    if distribution == "normal":
        # Center the distribution between the specified bounds.
        mean = (min_value + max_value) / 2

        # Approximately 99.7% of an ideal normal distribution
        # lies within three standard deviations of its mean.
        std_dev = (max_value - min_value) / 6

        values = []

        for _ in range(size):
            value = round(rng.gauss(mean, std_dev))

            # Clamp extreme values to guarantee valid bounds.
            value = max(min_value, min(max_value, value))

            values.append(value)

        return values

    # Uniform, sorted, and reverse datasets start from
    # the same uniformly generated values for a given seed.
    values = [
        rng.randint(min_value, max_value)
        for _ in range(size)
    ]

    if distribution == "sorted":
        values.sort()

    elif distribution == "reverse":
        values.sort(reverse=True)

    return values

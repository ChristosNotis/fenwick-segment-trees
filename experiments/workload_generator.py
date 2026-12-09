"""
Workload generation for data structure benchmarks.

Provides reproducible sequences of range queries and
point updates that can be shared across implementations.
"""

import random
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Query:
    """
    Represent a range query over an inclusive interval [l, r].

    Both positions use 1-based indexing.
    """

    l: int
    r: int


@dataclass(frozen=True, slots=True)
class Update:
    """
    Represent a point update at a 1-based position.

    val is the replacement value used by Segment Tree
    and Naive Array.

    delta is the additive change used by Fenwick Tree.
    """

    i: int
    val: int
    delta: int


# A workload may contain either type of operation.
Operation = Query | Update


def generate_workload(
    values: list[int],
    num_queries: int = 10_000,
    num_updates: int = 10_000,
    min_value: int = -1000,
    max_value: int = 1000,
    min_range_length: int = 1,
    max_range_length: int | None = None,
    seed: int = 42,
    mixed: bool = True
) -> list[Operation]:
    """
    Generate a reproducible workload for a given dataset.

    Parameters:
        values: Initial dataset.
        num_queries: Exact number of range queries.
        num_updates: Exact number of point updates.
        min_value: Minimum replacement value.
        max_value: Maximum replacement value.
        min_range_length: Minimum query interval length.
        max_range_length: Maximum query interval length.
            None allows intervals up to the dataset size.
        seed: Seed for reproducible random generation.
        mixed: Shuffle queries and updates when True.
            Otherwise, generate all queries before updates.

    Returns:
        An ordered list of Query and Update objects.

    Raises:
        ValueError: If the input configuration is invalid.

    Time complexity: O(n + m).
    Space complexity: O(n + m).

    Here, n is the dataset size and m is the total
    number of operations.
    """
    if not values:
        raise ValueError("Values must not be empty")

    if num_queries < 0 or num_updates < 0:
        raise ValueError("Operation counts must be non-negative")

    if min_value > max_value:
        raise ValueError("Invalid value bounds")

    size = len(values)

    if max_range_length is None:
        max_range_length = size

    if not 1 <= min_range_length <= max_range_length <= size:
        raise ValueError("Invalid query length bounds")

    # Use a local generator to avoid changing global random state.
    rng = random.Random(seed)

    # Maintain a temporary reference state to calculate
    # the correct delta, including repeated updates.
    reference = values.copy()

    # Build an operation schedule with exact counts,
    # rather than relying on probabilistic selection.
    schedule = (
        ["query"] * num_queries
        + ["update"] * num_updates
    )

    if mixed:
        rng.shuffle(schedule)

    workload: list[Operation] = []

    for operation in schedule:

        if operation == "query":

            # Sample the interval length first, allowing
            # controlled experiments on query range sizes.
            length = rng.randint(
                min_range_length,
                max_range_length
            )

            # Choose a starting position that ensures
            # the entire interval remains inside the dataset.
            l = rng.randint(1, size - length + 1)
            r = l + length - 1

            workload.append(Query(l, r))

        else:
            i = rng.randint(1, size)
            val = rng.randint(min_value, max_value)

            # Convert replacement semantics into
            # additive update semantics for Fenwick Tree.
            delta = val - reference[i - 1]

            workload.append(Update(i, val, delta))

            # Track the new value so future updates to the
            # same position use the correct previous value.
            reference[i - 1] = val

    return workload

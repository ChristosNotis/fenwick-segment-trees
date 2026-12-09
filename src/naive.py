class NaiveArray:
    """
    Plain array supporting range sums, range minima,
    and point updates through direct traversal.

    Uses 1-based indexing to match the Fenwick Tree
    and Segment Tree interfaces.

    This implementation serves as the baseline for
    experimental performance comparisons.

    Space complexity: O(n).
    """

    def __init__(self, values: list[int], operation: str = "sum"):
        """
        Initialize the array from a nonempty list of values.

        Supported operations: sum and min.

        Time complexity: O(n).
        """
        if not values:
            raise ValueError("Values must not be empty")

        if operation not in ("sum", "min"):
            raise ValueError("Unsupported operation")

        self.size = len(values)
        self.operation = operation

        # Copy the input so that updates do not modify
        # the original dataset used by other structures.
        self.values = values.copy()

    def query(self, l: int, r: int) -> int:
        """
        Return the sum or minimum of the inclusive range [l, r].

        Let k = r - l + 1 be the number of queried elements.

        Time complexity: O(k), or O(n) in the worst case.
        Auxiliary space complexity: O(k) due to list slicing.
        """
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        # Convert the 1-based inclusive interval into
        # a 0-based Python slice with an exclusive upper bound.
        segment = self.values[l - 1:r]

        if self.operation == "sum":
            return sum(segment)

        return min(segment)

    def update(self, i: int, val: int) -> None:
        """
        Replace the element at position i with val.

        Unlike tree-based structures, a plain array does
        not maintain any precomputed interval results.

        Time complexity: O(1).
        Auxiliary space complexity: O(1).
        """
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        # Convert the logical position into a Python list index.
        self.values[i - 1] = val

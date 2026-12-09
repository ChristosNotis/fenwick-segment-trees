class FenwickTree:
    """
    Fenwick Tree (Binary Indexed Tree) for efficient
    point updates and range sum queries.

    Uses 1-based indexing.

    Space complexity: O(n).
    """

    def __init__(self, size: int):
        """
        Initialize a Fenwick Tree with zero values.

        Time complexity: O(n).
        """
        if size <= 0:
            raise ValueError("Size must be positive")

        self.size = size
        self.tree = [0] * (size + 1)

    def update(self, i: int, delta: int) -> None:
        """
        Add delta to the element at position i.

        Time complexity: O(log n).
        """
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        while i <= self.size:
            self.tree[i] += delta
            i += i & -i

    def prefix_sum(self, i: int) -> int:
        """
        Return the sum of elements from position 1 to i.

        Position 0 represents an empty prefix.

        Time complexity: O(log n).
        """
        if not 0 <= i <= self.size:
            raise IndexError("Index out of bounds")

        total = 0

        while i > 0:
            total += self.tree[i]
            i -= i & -i

        return total

    def range_sum(self, l: int, r: int) -> int:
        """
        Return the sum of elements in the inclusive
        range [l, r].

        Time complexity: O(log n).
        """
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        return self.prefix_sum(r) - self.prefix_sum(l - 1)

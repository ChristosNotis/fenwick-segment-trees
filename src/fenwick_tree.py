class FenwickTree:
    """Maintain sums for a 1-based array that starts with all zeros.

    The expression i & -i isolates the lowest set bit of i, called lowbit.
    Each tree[i] sums a block of that length ending at i. For example,
    the lowbit of 12 is 4, so tree[12] sums positions 9 through 12.
    """

    def __init__(self, size: int):
        if size <= 0:
            raise ValueError("Size must be positive")

        self.size = size
        # Leave index 0 unused so positions 1 through size map directly to the list.
        self.tree = [0] * (size + 1)

    def update(self, i: int, delta: int) -> None:
        """Add delta to the value at position i."""
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        while i <= self.size:
            self.tree[i] += delta
            # Jump to the next block that also contains the updated position.
            i += i & -i

    def prefix_sum(self, i: int) -> int:
        """Return the sum of positions 1 through i. The empty prefix has sum 0."""
        if not 0 <= i <= self.size:
            raise IndexError("Index out of bounds")

        total = 0

        while i > 0:
            total += self.tree[i]
            # Skip the block just counted and continue with the positions to its left.
            i -= i & -i

        return total

    def range_sum(self, l: int, r: int) -> int:
        """Return the sum from position l through position r, including both ends."""
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        # Subtract the prefix ending just before l to isolate the requested range.
        return self.prefix_sum(r) - self.prefix_sum(l - 1)

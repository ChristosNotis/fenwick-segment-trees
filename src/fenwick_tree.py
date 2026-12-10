class FenwickTree:
    """
    Fenwick Tree (Binary Indexed Tree) for efficient
    point updates and range sum queries.

    Uses 1-based indexing.

    The expression i & -i isolates the lowest set bit of i, called lowbit.
    Each tree[i] sums a block of that length ending at i. For example,
    the lowbit of 12 is 4, so tree[12] sums positions 9 through 12.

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
        self.tree = [0] * (size + 1)  # Index 0 is unused.

    @classmethod
    def from_values(
        cls,
        values: list[int]
    ) -> "FenwickTree":
        """
        Construct a Fenwick Tree from an existing list
        of values in linear time.

        Instead of performing an independent point update
        for each element, propagate accumulated block sums
        directly to their parent positions.

        Uses 1-based indexing internally and preserves
        the original input list.

        Parameters:
            values: A nonempty list of integer values.

        Returns:
            A fully initialized FenwickTree instance.

        Raises:
            ValueError: If the input list is empty.

        Time complexity: O(n).
        Space complexity: O(n).
        Auxiliary space complexity: O(1), excluding
            the storage required by the returned tree.
        """
        if not values:
            raise ValueError("Values must not be empty")

        # Initialize an empty tree using the existing constructor.
        fenwick = cls(len(values))

        # Process positions in ascending order so that every
        # node receives its preceding block contributions
        # before propagating its accumulated sum.
        for i, value in enumerate(values, start=1):

            # Add the original value without overwriting
            # contributions received from earlier positions.
            fenwick.tree[i] += value

            # Find the next node responsible for a larger
            # interval containing the current block.
            parent = i + (i & -i)

            # Propagate the complete block sum only when
            # the parent is inside the allocated tree.
            if parent <= fenwick.size:
                fenwick.tree[parent] += fenwick.tree[i]

        return fenwick


    def update(self, i: int, delta: int) -> None:
        """
        Add delta to the element at position i.

        Time complexity: O(log n).
        """
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        while i <= self.size:
            self.tree[i] += delta
            i += i & -i  # Jump to the next block containing the updated position.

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
            i -= i & -i  # Move to the position just before the block we counted.

        return total

    def range_sum(self, l: int, r: int) -> int:
        """
        Return the sum of elements in the inclusive
        range [l, r].

        Time complexity: O(log n).
        """
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        # Subtract the prefix ending just before l to isolate the requested range.
        return self.prefix_sum(r) - self.prefix_sum(l - 1)

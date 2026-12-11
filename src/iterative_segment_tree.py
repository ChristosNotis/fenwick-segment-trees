
class IterativeSegmentTree:
    """
    Iterative segment tree supporting range sums,
    range minima, and point updates.

    Uses a compact array of size 2 * n and
    bottom-up construction.

    Public indices are 1-based and ranges are inclusive.

    Space complexity: O(n).
    """

    def __init__(
        self,
        values: list[int],
        operation: str = "sum"
    ):
        if operation not in ("sum", "min"):
            raise ValueError("Unsupported operation")

        self.operation = operation
        self.build(values)

    def _combine(self, left: int, right: int) -> int:
        """Combine two results using the selected operation."""
        if self.operation == "sum":
            return left + right

        return min(left, right)

    def build(self, values: list[int]) -> None:
        """
        Construct the tree using a bottom-up approach.

        Time complexity: O(n).
        Auxiliary space complexity: O(1),
        excluding tree storage.
        """
        if not values:
            raise ValueError("Values must not be empty")

        self.size = len(values)
        self.tree = [0] * (2 * self.size)

        # Store the original values in the leaf positions.
        for i, value in enumerate(
            values,
            start=self.size
        ):
            self.tree[i] = value

        # Build internal nodes from bottom to top.
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = self._combine(
                self.tree[2 * i],
                self.tree[2 * i + 1]
            )

    def query(self, l: int, r: int) -> int:
        """
        Return the sum or minimum of the inclusive
        range [l, r].

        Time complexity: O(log n).
        Auxiliary space complexity: O(1).
        """
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        # Convert the public inclusive range into
        # an internal half-open range [left, right).
        left = self.size + l - 1
        right = self.size + r

        result = None

        while left < right:

            # Include the left boundary if it is
            # a right child.
            if left % 2 == 1:
                value = self.tree[left]

                result = (
                    value
                    if result is None
                    else self._combine(result, value)
                )

                left += 1

            # Include the rightmost node if necessary.
            if right % 2 == 1:
                right -= 1
                value = self.tree[right]

                result = (
                    value
                    if result is None
                    else self._combine(result, value)
                )

            # Move both boundaries to the parent level.
            left //= 2
            right //= 2

        # Every valid nonempty range selects at least one node.
        assert result is not None

        return result

    def update(self, i: int, val: int) -> None:
        """
        Replace the element at position i with val.

        Time complexity: O(log n).
        Auxiliary space complexity: O(1).
        """
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        # Locate the leaf directly.
        node = self.size + i - 1
        self.tree[node] = val

        # Recompute ancestors until reaching the root.
        while node > 1:
            node //= 2

            self.tree[node] = self._combine(
                self.tree[2 * node],
                self.tree[2 * node + 1]
            )

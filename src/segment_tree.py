class SegmentTree:
    """Store sums or minima over 1-based intervals with inclusive endpoints.

    Each node stores the result for its whole interval. The root at index 1
    covers all positions. For a node at index i, its children are at 2 * i
    and 2 * i + 1 and cover the left and right halves of its interval.
    """

    def __init__(self, values: list[int], operation: str = "sum"):
        if operation not in ("sum", "min"):
            raise ValueError("Unsupported operation")

        self.operation = operation
        self.build(values)

    def build(self, values: list[int]) -> None:
        """Rebuild the tree from values using the current operation."""
        if not values:
            raise ValueError("Values must not be empty")

        self.size = len(values)
        # Reserve space for gaps in the array indices when the tree is uneven.
        self.tree = [0] * (4 * self.size)

        self._build(1, 1, self.size, values)

    def _combine(self, left: int, right: int) -> int:
        """Merge two interval results using the same rule in build and query."""
        if self.operation == "sum":
            return left + right

        return min(left, right)
    
    def _build(
        self,
        node: int,
        left: int,
        right: int,
        values: list[int]
    ) -> None:

        # A leaf covers one position.
        if left == right:
            self.tree[node] = values[left - 1]  # List indices start at 0.
            return

        # Split the interval into [left, mid] and [mid + 1, right].
        mid = (left + right) // 2

        self._build(2 * node, left, mid, values)
        self._build(2 * node + 1, mid + 1, right, values)

        # Once both children are ready, store the result for the whole interval.
        self.tree[node] = self._combine(
            self.tree[2 * node],
            self.tree[2 * node + 1]
        )

    def query(self, l: int, r: int) -> int:
        """Return the sum or minimum from position l through position r."""
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        return self._query(1, 1, self.size, l, r)

    def _query(
        self,
        node: int,
        left: int,
        right: int,
        l: int,
        r: int
    ) -> int:
        """Return the result over the part of [left, right] that overlaps [l, r]."""

        # A fully covered node already holds the result for its whole interval.
        if l <= left and right <= r:
            return self.tree[node]

        mid = (left + right) // 2

        # When the query ends at or before mid, only the left child overlaps.
        if r <= mid:
            return self._query(
                2 * node, left, mid, l, r
            )

        # When the query starts after mid, only the right child overlaps.
        if l > mid:
            return self._query(
                2 * node + 1, mid + 1, right, l, r
            )

        # The query crosses mid. Keep its bounds and search a smaller node interval
        # in each child, then combine the two results.
        left_result = self._query(
            2 * node, left, mid, l, r
        )

        right_result = self._query(
            2 * node + 1, mid + 1, right, l, r
        )

        return self._combine(left_result, right_result)

    def update(self, i: int, val: int) -> None:
        """Replace the value at position i with val."""
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        self._update(1, 1, self.size, i, val)

    def _update(
        self,
        node: int,
        left: int,
        right: int,
        i: int,
        val: int
    ) -> None:

        # The leaf stores the value for the single position being updated.
        if left == right:
            self.tree[node] = val
            return

        mid = (left + right) // 2

        # Only the child containing position i needs to be updated.
        if i <= mid:  # The midpoint belongs to the left interval.
            self._update(
                2 * node, left, mid, i, val
            )
        else:
            self._update(
                2 * node + 1, mid + 1, right, i, val
            )

        # On the way back to the root, recompute each ancestor from both children.
        self.tree[node] = self._combine(
            self.tree[2 * node],
            self.tree[2 * node + 1]
        )

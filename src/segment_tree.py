class SegmentTree:

    def __init__(self, values: list[int], operation: str = "sum"):
        if operation not in ("sum", "min"):
            raise ValueError("Unsupported operation")

        self.operation = operation
        self.build(values)

    def build(self, values: list[int]) -> None:
        if not values:
            raise ValueError("Values must not be empty")

        self.size = len(values)
        self.tree = [0] * (4 * self.size)

        self._build(1, 1, self.size, values)

    def _combine(self, left: int, right: int) -> int:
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

        # Base case
        if left == right:
            self.tree[node] = values[left - 1]
            return

        mid = (left + right) // 2

        # Build left subtree
        self._build(2 * node, left, mid, values)

        # Build right subtree
        self._build(2 * node + 1, mid + 1, right, values)

        # Combine children
        self.tree[node] = self._combine(
            self.tree[2 * node],
            self.tree[2 * node + 1]
        )

    def query(self, l: int, r: int) -> int:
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

        # Complete overlap
        if l <= left and right <= r:
            return self.tree[node]

        mid = (left + right) // 2

        # Query lies entirely in the left subtree
        if r <= mid:
            return self._query(
                2 * node, left, mid, l, r
            )

        # Query lies entirely in the right subtree
        if l > mid:
            return self._query(
                2 * node + 1, mid + 1, right, l, r
            )

        # Query overlaps both subtrees
        left_result = self._query(
            2 * node, left, mid, l, r
        )

        right_result = self._query(
            2 * node + 1, mid + 1, right, l, r
        )

        return self._combine(left_result, right_result)

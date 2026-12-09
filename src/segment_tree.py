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
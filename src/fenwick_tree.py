class FenwickTree:

    def __init__(self, size: int):
        if size <= 0:
            raise ValueError("Size must be positive")

        self.size = size
        self.tree = [0] * (size + 1)

    def update(self, i: int, delta: int) -> None:
        if not 1 <= i <= self.size:
            raise IndexError("Index out of bounds")

        while i <= self.size:
            self.tree[i] += delta
            i += i & -i

    def prefix_sum(self, i: int) -> int:
        if not 0 <= i <= self.size:
            raise IndexError("Index out of bounds")

        total = 0

        while i > 0:
            total += self.tree[i]
            i -= i & -i

        return total

    def range_sum(self, l: int, r: int) -> int:
        if not 1 <= l <= r <= self.size:
            raise IndexError("Invalid range")

        return self.prefix_sum(r) - self.prefix_sum(l - 1)
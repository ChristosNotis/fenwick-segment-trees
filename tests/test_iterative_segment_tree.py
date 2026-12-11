import random
import unittest

from src.iterative_segment_tree import IterativeSegmentTree
from src.segment_tree import SegmentTree


class TestIterativeSegmentTree(unittest.TestCase):

    def setUp(self):
        self.values = [1, 3, 5, 7, 9]

    def test_range_sum(self):
        tree = IterativeSegmentTree(self.values, "sum")

        self.assertEqual(tree.query(2, 4), 15)
        self.assertEqual(tree.query(1, 3), 9)
        self.assertEqual(tree.query(1, 5), 25)

    def test_range_min(self):
        tree = IterativeSegmentTree(self.values, "min")

        self.assertEqual(tree.query(1, 5), 1)
        self.assertEqual(tree.query(2, 4), 3)
        self.assertEqual(tree.query(3, 5), 5)

    def test_point_update_sum(self):
        tree = IterativeSegmentTree(self.values, "sum")

        tree.update(3, 10)

        self.assertEqual(tree.query(1, 5), 30)
        self.assertEqual(tree.query(2, 4), 20)
        self.assertEqual(tree.query(3, 3), 10)

    def test_point_update_min(self):
        tree = IterativeSegmentTree(self.values, "min")

        tree.update(1, 12)

        self.assertEqual(tree.query(1, 5), 3)

        tree.update(4, -5)

        self.assertEqual(tree.query(1, 5), -5)
        self.assertEqual(tree.query(4, 4), -5)

    def test_single_element(self):
        for operation in ("sum", "min"):
            with self.subTest(operation=operation):
                tree = IterativeSegmentTree([10], operation)

                self.assertEqual(tree.query(1, 1), 10)

                tree.update(1, 20)

                self.assertEqual(tree.query(1, 1), 20)

    def test_negative_values(self):
        values = [-4, -2, -8, 3, 5]

        sum_tree = IterativeSegmentTree(values, "sum")
        min_tree = IterativeSegmentTree(values, "min")

        self.assertEqual(sum_tree.query(1, 5), -6)
        self.assertEqual(min_tree.query(1, 5), -8)

    def test_power_of_two(self):
        values = list(range(1, 9))
        tree = IterativeSegmentTree(values)

        self.assertEqual(tree.query(1, 8), 36)
        self.assertEqual(tree.query(3, 6), 18)

    def test_non_power_of_two(self):
        values = list(range(1, 8))
        tree = IterativeSegmentTree(values)

        self.assertEqual(tree.query(1, 7), 28)
        self.assertEqual(tree.query(2, 6), 20)

    def test_rebuild(self):
        for operation in ("sum", "min"):
            with self.subTest(operation=operation):
                tree = IterativeSegmentTree(
                    self.values, operation
                )

                tree.build([10, 20, 30])

                expected = 60 if operation == "sum" else 10

                self.assertEqual(tree.size, 3)
                self.assertEqual(tree.query(1, 3), expected)
                self.assertEqual(len(tree.tree), 6)

    def test_invalid_range(self):
        tree = IterativeSegmentTree(self.values)

        for l, r in [(0, 3), (3, 2), (1, 6), (-1, 2)]:
            with self.subTest(l=l, r=r):
                with self.assertRaises(IndexError):
                    tree.query(l, r)

    def test_invalid_update(self):
        tree = IterativeSegmentTree(self.values)

        for index in (-1, 0, 6):
            with self.subTest(index=index):
                with self.assertRaises(IndexError):
                    tree.update(index, 100)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            IterativeSegmentTree([])

    def test_invalid_operation(self):
        with self.assertRaises(ValueError):
            IterativeSegmentTree(
                self.values, "unsupported"
            )

    def test_randomized_correctness(self):
        rng = random.Random(42)

        sizes = [1, 2, 3, 5, 7, 8, 16, 31, 64, 100]

        for operation in ("sum", "min"):
            for n in sizes:
                with self.subTest(operation=operation, n=n):

                    values = [
                        rng.randint(-1000, 1000)
                        for _ in range(n)
                    ]

                    reference = values.copy()

                    iterative = IterativeSegmentTree(
                        values, operation
                    )

                    recursive = SegmentTree(
                        values, operation
                    )

                    for _ in range(500):

                        if rng.random() < 0.5:
                            l = rng.randint(1, n)
                            r = rng.randint(l, n)

                            if operation == "sum":
                                expected = sum(reference[l - 1:r])
                            else:
                                expected = min(reference[l - 1:r])

                            self.assertEqual(
                                iterative.query(l, r),
                                expected
                            )

                            self.assertEqual(
                                recursive.query(l, r),
                                expected
                            )

                        else:
                            index = rng.randint(1, n)
                            value = rng.randint(-1000, 1000)

                            iterative.update(index, value)
                            recursive.update(index, value)

                            reference[index - 1] = value

                            self.assertEqual(
                                iterative.query(index, index),
                                value
                            )

                            self.assertEqual(
                                recursive.query(index, index),
                                value
                            )

                            expected = (
                                sum(reference)
                                if operation == "sum"
                                else min(reference)
                            )

                            self.assertEqual(
                                iterative.query(1, n),
                                expected
                            )

                            self.assertEqual(
                                recursive.query(1, n),
                                expected
                            )

    def test_compact_storage(self):
        for n in (1, 5, 100, 1000):
            with self.subTest(n=n):

                values = [1] * n

                iterative = IterativeSegmentTree(values)
                recursive = SegmentTree(values)

                self.assertEqual(len(iterative.tree), 2 * n)
                self.assertEqual(len(recursive.tree), 4 * n)


if __name__ == "__main__":
    unittest.main()
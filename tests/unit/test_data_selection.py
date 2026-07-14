import unittest

from sfor_cl.data.prepare import deterministic_indices, deterministic_split


class DataSelectionTest(unittest.TestCase):
    def test_indices_are_sorted_unique_and_reproducible(self) -> None:
        first = deterministic_indices(100, 12, seed=42)
        second = deterministic_indices(100, 12, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(first, tuple(sorted(set(first))))
        self.assertEqual(len(first), 12)

    def test_excess_sample_request_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            deterministic_indices(3, 4, seed=42)

    def test_split_is_disjoint_and_complete(self) -> None:
        train, test = deterministic_split(25, test_count=5, seed=42)

        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(train) | set(test), set(range(25)))


if __name__ == "__main__":
    unittest.main()

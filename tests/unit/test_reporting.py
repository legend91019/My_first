import unittest

from sfor_cl.reporting.aggregate import AggregationError, aggregate_three_seeds


class ReportingTest(unittest.TestCase):
    def test_three_seed_mean_and_sample_standard_deviation(self) -> None:
        rows = [
            {"method": "sfor", "seed": 42, "aa": 1.0},
            {"method": "sfor", "seed": 2026, "aa": 2.0},
            {"method": "sfor", "seed": 38, "aa": 3.0},
        ]

        aggregate = aggregate_three_seeds(rows, group_by=("method",), value="aa")

        self.assertEqual(
            aggregate, ({"method": "sfor", "aa_mean": 2.0, "aa_std": 1.0, "n": 3},)
        )

    def test_missing_seed_is_a_hard_error(self) -> None:
        rows = [
            {"method": "sfor", "seed": 42, "aa": 1.0},
            {"method": "sfor", "seed": 38, "aa": 3.0},
        ]

        with self.assertRaisesRegex(AggregationError, "2026"):
            aggregate_three_seeds(rows, group_by=("method",), value="aa")


if __name__ == "__main__":
    unittest.main()

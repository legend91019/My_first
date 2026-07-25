import unittest

from sfor_cl.reporting.revision import attach_intransigence


class RevisionReportingTest(unittest.TestCase):
    def test_intransigence_joins_exact_single_task_reference(self) -> None:
        runs = [
            {
                "model": "qwen3_4b_base",
                "benchmark": "trace",
                "method": "sfor",
                "seed": 42,
                "acquisition_scores": [0.8, 0.9],
                "bwt": -0.02,
            }
        ]
        references = [
            {
                "model": "qwen3_4b_base",
                "benchmark": "trace",
                "seed": 42,
                "reference_type": "single_task_lora",
                "scores": [0.85, 0.95],
            }
        ]

        result = attach_intransigence(runs, references)

        self.assertAlmostEqual(result[0]["intransigence"], 0.05)
        self.assertAlmostEqual(result[0]["negative_intransigence"], -0.05)

    def test_missing_reference_is_a_hard_error(self) -> None:
        run = {
            "model": "qwen3_4b_base",
            "benchmark": "trace",
            "method": "sfor",
            "seed": 42,
            "acquisition_scores": [0.8],
        }

        with self.assertRaisesRegex(ValueError, "missing single-task reference"):
            attach_intransigence([run], [])


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from sfor_cl.evaluation.sequence import sequence_summary


class SequenceMetricTest(unittest.TestCase):
    def test_aa_bwt_and_forgetting_follow_paper_formulas(self) -> None:
        matrix = np.array(
            [
                [0.8, np.nan, np.nan],
                [0.7, 0.9, np.nan],
                [0.6, 0.8, 1.0],
            ],
            dtype=np.float64,
        )

        summary = sequence_summary(matrix)

        self.assertAlmostEqual(summary.aa, 0.8)
        self.assertAlmostEqual(summary.bwt, -0.15)
        self.assertAlmostEqual(summary.fm, 0.15)

    def test_future_task_scores_must_be_missing(self) -> None:
        matrix = np.array([[0.5, 0.2], [0.4, 0.6]])

        with self.assertRaisesRegex(ValueError, "future"):
            sequence_summary(matrix)


if __name__ == "__main__":
    unittest.main()

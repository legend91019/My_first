import unittest

from sfor_cl.evaluation.metrics import class_accuracy, official_exact_match, rouge_l_f1
from sfor_cl.evaluation.parsers import (
    parse_choice,
    parse_exact_class_label,
    parse_numeric_answer,
)


class MetricTest(unittest.TestCase):
    def test_numeric_parser_handles_boxed_commas_signs_and_decimals(self) -> None:
        self.assertEqual(
            parse_numeric_answer("Therefore \\boxed{-1,234.50}"), "-1234.5"
        )
        self.assertEqual(parse_numeric_answer("work... #### 42"), "42")
        self.assertIsNone(parse_numeric_answer("no numeric answer"))

    def test_scienceqa_choice_parser_rejects_ambiguous_output(self) -> None:
        self.assertEqual(parse_choice("The answer is (C)."), "C")
        self.assertIsNone(parse_choice("Either A or B"))

    def test_classification_is_sample_accuracy_not_token_accuracy(self) -> None:
        score, failures = class_accuracy(
            predictions=("World", "business news", "unknown"),
            references=("world", "business", "sports"),
            labels=("world", "sports", "business", "science"),
        )

        self.assertAlmostEqual(score, 2 / 3)
        self.assertEqual(failures, 1)

    def test_official_exact_match_rejects_explanatory_or_unknown_output(self) -> None:
        labels = ("Company", "Educational Institution")

        self.assertEqual(parse_exact_class_label("company!", labels), "Company")
        self.assertIsNone(parse_exact_class_label("The answer is Company", labels))
        score, failures = official_exact_match(
            predictions=("company!", "The answer is Educational Institution"),
            references=("Company", "Educational Institution"),
            labels=labels,
        )

        self.assertEqual(score, 0.5)
        self.assertEqual(failures, 1)

    def test_rouge_l_uses_f1_of_longest_common_subsequence(self) -> None:
        self.assertAlmostEqual(rouge_l_f1("a b c", "a c"), 0.8)


if __name__ == "__main__":
    unittest.main()

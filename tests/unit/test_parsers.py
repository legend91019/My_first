import unittest

from sfor_cl.config.schema import TaskConfig
from sfor_cl.evaluation.parsers import parse_class_label
from sfor_cl.training.runner import _score_predictions


class ClassLabelParserTest(unittest.TestCase):
    def test_multi_digit_label_does_not_collide_with_single_digit_labels(self) -> None:
        labels = tuple(str(index) for index in range(14))

        self.assertEqual(parse_class_label("10", labels), "10")
        self.assertEqual(parse_class_label("Label: 13", labels), "13")

    def test_multiple_distinct_label_tokens_are_rejected(self) -> None:
        labels = tuple(str(index) for index in range(14))

        self.assertIsNone(parse_class_label("either 1 or 10", labels))

    def test_nested_semantic_label_prefers_the_complete_option(self) -> None:
        labels = (
            "very negative",
            "negative",
            "neutral",
            "positive",
            "very positive",
        )

        self.assertEqual(parse_class_label("very negative", labels), "very negative")
        self.assertEqual(
            parse_class_label("Answer: very positive.", labels), "very positive"
        )
        self.assertIsNone(
            parse_class_label("very negative or positive", labels)
        )

    def test_classification_parsing_uses_schema_labels(
        self,
    ) -> None:
        task = TaskConfig(
            name="dbpedia_14",
            metric="class_accuracy",
            labels=tuple(str(index) for index in range(14)),
        )

        score, failures = _score_predictions(task, ["13"], ["0"])

        self.assertEqual(score, 0.0)
        self.assertEqual(failures, 0)


if __name__ == "__main__":
    unittest.main()

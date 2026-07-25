import unittest

from sfor_cl.evaluation.parsers import parse_class_label


class ClassLabelParserTest(unittest.TestCase):
    def test_multi_digit_label_does_not_collide_with_single_digit_labels(self) -> None:
        labels = tuple(str(index) for index in range(14))

        self.assertEqual(parse_class_label("10", labels), "10")
        self.assertEqual(parse_class_label("Label: 13", labels), "13")

    def test_multiple_distinct_label_tokens_are_rejected(self) -> None:
        labels = tuple(str(index) for index in range(14))

        self.assertIsNone(parse_class_label("either 1 or 10", labels))


if __name__ == "__main__":
    unittest.main()

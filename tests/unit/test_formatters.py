import unittest

from sfor_cl.data.formatters import format_task


class FormatterTest(unittest.TestCase):
    def test_scienceqa_formats_choices_and_letter_target(self) -> None:
        example = format_task(
            "scienceqa",
            {"question": "Which?", "choices": ["one", "two", "three"], "answer": 1},
        )

        self.assertIn("A. one", example.prompt)
        self.assertIn("B. two", example.prompt)
        self.assertEqual(example.target, "B")

    def test_gsm8k_keeps_reasoning_reference_for_numeric_parser(self) -> None:
        example = format_task("gsm8k", {"question": "1+1?", "answer": "work #### 2"})

        self.assertEqual(example.target, "work #### 2")


if __name__ == "__main__":
    unittest.main()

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

    def test_pair_classification_tasks_include_both_inputs(self) -> None:
        rows = {
            "mnli": {"premise": "p", "hypothesis": "h", "label": 1},
            "qqp": {"question1": "q1", "question2": "q2", "label": 0},
            "rte": {"sentence1": "s1", "sentence2": "s2", "label": 1},
            "wic": {"word": "w", "sentence1": "s1", "sentence2": "s2", "label": 0},
            "cb": {"premise": "p", "hypothesis": "h", "label": 2},
            "boolq": {"passage": "p", "question": "q", "label": 1},
        }

        for task, row in rows.items():
            with self.subTest(task=task):
                example = format_task(task, row)
                self.assertTrue(
                    all(
                        value in example.prompt
                        for value in row.values()
                        if isinstance(value, str)
                    )
                )

    def test_yahoo_answers_uses_topic_as_target(self) -> None:
        example = format_task(
            "yahoo_answers_topics",
            {
                "question_title": "title",
                "question_content": "content",
                "best_answer": "answer",
                "topic": 7,
            },
        )

        self.assertEqual(example.target, "7")


if __name__ == "__main__":
    unittest.main()

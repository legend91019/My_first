from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FormattedExample:
    prompt: str
    target: str


def _field(row: dict[str, Any], *names: str) -> str:
    for name in names:
        if name in row and row[name] is not None:
            return str(row[name])
    raise KeyError(f"none of the expected fields are present: {names}")


def classification(row: dict[str, Any]) -> FormattedExample:
    text = _field(row, "text", "content", "sentence", "question")
    return FormattedExample(
        f"Classify the following text:\n{text}\nLabel:", str(row["label"])
    )


def instruction(row: dict[str, Any]) -> FormattedExample:
    prompt = _field(row, "instruction", "question", "dialogue", "article")
    context = str(row.get("input", "")).strip()
    if context:
        prompt = f"{prompt}\n\nInput:\n{context}"
    target = _field(row, "output", "answer", "summary", "code")
    return FormattedExample(prompt, target)


FORMATTERS: dict[str, Callable[[dict[str, Any]], FormattedExample]] = {
    "classification": classification,
    "instruction": instruction,
}


def format_task(task: str, row: dict[str, Any]) -> FormattedExample:
    if task == "scienceqa":
        choices = row.get("choices") or row.get("choice")
        if not isinstance(choices, (list, tuple)) or not choices:
            raise ValueError("ScienceQA example has no answer choices")
        options = "\n".join(
            f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices)
        )
        answer = row["answer"]
        target = (
            chr(65 + int(answer))
            if isinstance(answer, int)
            else str(answer).strip().upper()
        )
        prompt = (
            f"Answer the multiple-choice question.\n{row['question']}\n"
            f"{options}\nAnswer:"
        )
        return FormattedExample(
            prompt,
            target,
        )
    if task == "gsm8k":
        return FormattedExample(str(row["question"]), str(row["answer"]))
    if task == "dialogsum":
        return FormattedExample(
            f"Summarize the dialogue:\n{row['dialogue']}\nSummary:", str(row["summary"])
        )
    if task == "codealpaca":
        return instruction(row)
    return classification(row)

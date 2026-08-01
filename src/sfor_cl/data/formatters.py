from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sfor_cl.data.official import OFFICIAL_TASK_SPECS, official_task_spec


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


def _classification_parts(
    row: dict[str, Any], fields: tuple[str, ...], label_field: str = "label"
) -> FormattedExample:
    parts = [f"{name}: {row[name]}" for name in fields if name in row]
    if len(parts) != len(fields):
        missing = sorted(set(fields) - set(row))
        raise KeyError(f"classification example is missing fields: {missing}")
    return FormattedExample(
        "Classify the following example:\n" + "\n".join(parts) + "\nLabel:",
        str(row[label_field]),
    )


def instruction(row: dict[str, Any]) -> FormattedExample:
    prompt = _field(row, "instruction", "question", "dialogue", "article")
    context = str(row.get("input", "")).strip()
    if context:
        prompt = f"{prompt}\n\nInput:\n{context}"
    target = _field(row, "output", "answer", "summary", "code")
    return FormattedExample(prompt, target)


def official_classification(task: str, row: dict[str, Any]) -> FormattedExample:
    """Format one immutable CL_Benchmark row with its full label vocabulary."""

    spec = official_task_spec(task)
    if row.get("label") not in spec.labels:
        raise ValueError(f"unknown label {row.get('label')!r} for {task}")
    sentence = _field(row, "sentence")
    instruction_text = (
        "What is the sentiment of the following paragraph? Choose one from the option."
        if spec.category == "SC"
        else "What is the topic of the following paragraph? Choose one from the option."
    )
    prompt = (
        f"Task: {spec.category}\n"
        f"Dataset: {task}\n"
        f"Instruction: {instruction_text}\n"
        f"Option: {', '.join(spec.labels)}\n"
        f"Text: {sentence}\n"
        "Answer:"
    )
    return FormattedExample(prompt, str(row["label"]))


FORMATTERS: dict[str, Callable[[dict[str, Any]], FormattedExample]] = {
    "classification": classification,
    "instruction": instruction,
}


def format_task(task: str, row: dict[str, Any]) -> FormattedExample:
    if task in OFFICIAL_TASK_SPECS:
        return official_classification(task, row)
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
    task_fields = {
        "mnli": ("premise", "hypothesis"),
        "qqp": ("question1", "question2"),
        "rte": ("sentence1", "sentence2"),
        "sst2": ("sentence",),
        "wic": ("word", "sentence1", "sentence2"),
        "cb": ("premise", "hypothesis"),
        "copa": ("premise", "question", "choice1", "choice2"),
        "multirc": ("paragraph", "question", "answer"),
        "boolq": ("passage", "question"),
        "yahoo_answers_topics": (
            "question_title",
            "question_content",
            "best_answer",
        ),
    }
    if task in task_fields:
        label_field = "topic" if task == "yahoo_answers_topics" else "label"
        return _classification_parts(row, task_fields[task], label_field)
    return classification(row)

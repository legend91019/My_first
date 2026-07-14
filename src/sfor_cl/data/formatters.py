from dataclasses import dataclass
from typing import Any, Callable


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
    return FormattedExample(f"Classify the following text:\n{text}\nLabel:", str(row["label"]))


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

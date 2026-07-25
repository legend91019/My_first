import re
from decimal import Decimal, InvalidOperation

_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")
_CHOICE = re.compile(r"(?<![A-Z0-9])([A-E])(?![A-Z0-9])", re.IGNORECASE)


def parse_numeric_answer(text: str) -> str | None:
    candidates = _NUMBER.findall(text)
    if not candidates:
        return None
    try:
        value = Decimal(candidates[-1].replace(",", ""))
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    normalized = format(value.normalize(), "f")
    return "0" if normalized in {"-0", "+0"} else normalized


def parse_choice(text: str) -> str | None:
    choices = {match.upper() for match in _CHOICE.findall(text)}
    return next(iter(choices)) if len(choices) == 1 else None


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def parse_class_label(text: str, labels: tuple[str, ...]) -> str | None:
    tokens = normalize_text(text).split()

    def contains_label(label: str) -> bool:
        expected = normalize_text(label).split()
        width = len(expected)
        return width > 0 and any(
            tokens[index : index + width] == expected
            for index in range(len(tokens) - width + 1)
        )

    candidates = [label for label in labels if contains_label(label)]
    return candidates[0] if len(candidates) == 1 else None

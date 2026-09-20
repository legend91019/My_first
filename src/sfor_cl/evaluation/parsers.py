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
    normalized = {
        label: normalize_text(label).split()
        for label in labels
        if normalize_text(label)
    }
    exact = [label for label, expected in normalized.items() if tokens == expected]
    if len(exact) == 1:
        return exact[0]

    matches: dict[str, list[tuple[int, int]]] = {}
    for label, expected in normalized.items():
        width = len(expected)
        spans = [
            (index, index + width)
            for index in range(len(tokens) - width + 1)
            if tokens[index : index + width] == expected
        ]
        if spans:
            matches[label] = spans

    candidates: set[str] = set()
    for label, spans in matches.items():
        for start, stop in spans:
            nested = any(
                other != label
                and len(normalized[other]) > len(normalized[label])
                and any(
                    other_start <= start and stop <= other_stop
                    for other_start, other_stop in other_spans
                )
                for other, other_spans in matches.items()
            )
            if not nested:
                candidates.add(label)
                break
    return next(iter(candidates)) if len(candidates) == 1 else None


def parse_exact_class_label(text: str, labels: tuple[str, ...]) -> str | None:
    """Apply normalized whole-string matching for official O-LoRA outputs."""

    normalized = normalize_text(text)
    matches = [label for label in labels if normalize_text(label) == normalized]
    return matches[0] if len(matches) == 1 else None

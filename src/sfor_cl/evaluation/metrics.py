import re
from collections.abc import Sequence

from sfor_cl.evaluation.parsers import parse_class_label


def class_accuracy(
    predictions: Sequence[str], references: Sequence[str], labels: tuple[str, ...]
) -> tuple[float, int]:
    if len(predictions) != len(references) or not predictions:
        raise ValueError("predictions and references must have equal non-zero length")
    correct = 0
    failures = 0
    for prediction, reference in zip(predictions, references, strict=True):
        parsed = parse_class_label(prediction, labels)
        failures += parsed is None
        correct += parsed is not None and parsed.lower() == reference.lower()
    return correct / len(references), failures


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.lower(), flags=re.UNICODE))


def rouge_l_f1(prediction: str, reference: str) -> float:
    predicted = _tokens(prediction)
    expected = _tokens(reference)
    if not predicted or not expected:
        return 1.0 if predicted == expected else 0.0
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for index, target in enumerate(expected, start=1):
            if token == target:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(predicted)
    recall = lcs / len(expected)
    return 2 * precision * recall / (precision + recall) if lcs else 0.0

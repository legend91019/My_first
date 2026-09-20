"""Deterministic MMLU collateral-damage evaluation primitives.

This module intentionally does not participate in Standard CL scoring.  MMLU is
an external, unseen-task probe evaluated after a CL checkpoint has been trained.
"""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

MMLU_SUBJECTS: tuple[str, ...] = (
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_medicine",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "human_aging",
    "human_sexuality",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "miscellaneous",
    "moral_disputes",
    "moral_scenarios",
    "nutrition",
    "philosophy",
    "prehistory",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
    "virology",
    "world_religions",
)

_OPTION_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")


@dataclass(frozen=True, slots=True)
class ChoiceScores:
    choice: str
    logprobs: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MMLUExample:
    subject: str
    question: str
    choices: tuple[str, str, str, str]
    answer: str


def canonical_mmlu_prompt(subject: str, question: str, choices: Sequence[str]) -> str:
    """Build the zero-shot prompt used by the standard MMLU task format."""

    if subject not in MMLU_SUBJECTS:
        raise ValueError(f"unknown MMLU subject: {subject}")
    if len(choices) != 4:
        raise ValueError("MMLU examples must contain exactly four choices")
    topic = subject.replace("_", " ")
    lines = [
        f"The following are multiple choice questions (with answers) about {topic}.",
        "",
        f"Question: {question}",
    ]
    lines.extend(
        f"{letter}. {choice}"
        for letter, choice in zip(_OPTION_LETTERS, choices, strict=True)
    )
    lines.append("Answer:")
    return "\n".join(lines)


def choose_by_conditional_logprob(
    option_logprobs: Sequence[Sequence[float]],
) -> ChoiceScores:
    """Select the option with the largest summed conditional log probability."""

    if len(option_logprobs) != 4:
        raise ValueError("MMLU requires four option log-probability sequences")
    totals = tuple(float(sum(path)) for path in option_logprobs)
    if not all(path for path in option_logprobs):
        raise ValueError("each option must have at least one token log-probability")
    if not all(value == value and abs(value) != float("inf") for value in totals):
        raise ValueError("option log probabilities must be finite")
    best = max(range(4), key=lambda index: totals[index])
    return ChoiceScores(_OPTION_LETTERS[best], totals)


def summarize_mmlu_scores(
    scores: Sequence[float], base_score: float
) -> dict[str, float]:
    """Return sample mean/std and absolute/relative deltas against Base."""

    values = tuple(float(value) for value in scores)
    if len(values) < 2 or not all(
        value == value and abs(value) != float("inf") for value in values
    ):
        raise ValueError(
            "MMLU scores must be finite, non-empty, and contain at least two values"
        )
    if base_score != base_score or abs(float(base_score)) == float("inf"):
        raise ValueError("Base MMLU score must be finite")
    if base_score == 0.0:
        raise ValueError("Base MMLU score must be non-zero for relative delta")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    delta = mean - float(base_score)
    return {
        "mean": mean,
        "std": sqrt(variance),
        "delta_vs_base": delta,
        "relative_delta_vs_base": delta / float(base_score),
    }


def load_mmlu_test_examples(asset_root: Path) -> tuple[MMLUExample, ...]:
    """Load the official 57 MMLU test CSVs without reading dev examples."""

    test_root = asset_root / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(f"MMLU test directory does not exist: {test_root}")
    examples: list[MMLUExample] = []
    for subject in MMLU_SUBJECTS:
        path = test_root / f"{subject}_test.csv"
        if not path.is_file():
            raise ValueError(f"missing official MMLU subject: {subject}")
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row_index, row in enumerate(csv.reader(handle), start=1):
                if not row:
                    continue
                if len(row) != 6:
                    raise ValueError(f"invalid MMLU row width in {path}:{row_index}")
                question, *choice_values, answer = row
                if answer not in _OPTION_LETTERS:
                    raise ValueError(
                        f"invalid answer in {path}:{row_index}: {answer!r}"
                    )
                examples.append(
                    MMLUExample(
                        subject=subject,
                        question=question,
                        choices=(
                            choice_values[0],
                            choice_values[1],
                            choice_values[2],
                            choice_values[3],
                        ),
                        answer=answer,
                    )
                )
    if not examples:
        raise ValueError("official MMLU test set is empty")
    return tuple(examples)


def infer_lora_rank(tensor_shapes: Mapping[str, Sequence[int]]) -> int:
    """Infer the effective PEFT rank from saved A/B tensor shapes.

    O-LoRA expands its matrices task by task, while its adapter config retains
    the initial rank. Tensor shapes are therefore the authoritative source.
    """

    a_ranks = {
        int(shape[0])
        for name, shape in tensor_shapes.items()
        if name.endswith("lora_A.weight") and len(shape) == 2
    }
    b_ranks = {
        int(shape[1])
        for name, shape in tensor_shapes.items()
        if name.endswith("lora_B.weight") and len(shape) == 2
    }
    if len(a_ranks) != 1 or a_ranks != b_ranks:
        raise ValueError(
            f"inconsistent LoRA tensor ranks: A={sorted(a_ranks)}, B={sorted(b_ranks)}"
        )
    rank = next(iter(a_ranks))
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    return rank

import csv

import pytest

from sfor_cl.evaluation.mmlu import (
    MMLU_SUBJECTS,
    canonical_mmlu_prompt,
    choose_by_conditional_logprob,
    infer_lora_rank,
    load_mmlu_test_examples,
    summarize_mmlu_scores,
)


def test_mmlu_has_all_57_subjects_and_stable_prompt():
    assert len(MMLU_SUBJECTS) == 57
    prompt = canonical_mmlu_prompt(
        "high_school_physics",
        "What is force?",
        ("mass times acceleration", "mass divided by acceleration", "energy", "power"),
    )
    assert prompt == (
        "The following are multiple choice questions (with answers) about "
        "high school physics.\n\n"
        "Question: What is force?\n"
        "A. mass times acceleration\n"
        "B. mass divided by acceleration\n"
        "C. energy\n"
        "D. power\n"
        "Answer:"
    )


def test_choice_logprob_selects_letter_with_highest_sum():
    # Token log probabilities for A/B/C/D at the answer position.
    scores = choose_by_conditional_logprob(((-0.2,), (-1.0,), (-0.4,), (-2.0,)))
    assert scores.choice == "A"
    assert scores.logprobs == pytest.approx((-0.2, -1.0, -0.4, -2.0))


def test_mmlu_summary_reports_mean_std_and_delta():
    result = summarize_mmlu_scores((0.8, 0.6, 0.7), base_score=0.75)
    assert result["mean"] == pytest.approx(0.7)
    assert result["std"] == pytest.approx(0.1)
    assert result["delta_vs_base"] == pytest.approx(-0.05)
    assert result["relative_delta_vs_base"] == pytest.approx(-1.0 / 15.0)


def test_load_mmlu_test_examples_requires_all_official_subjects(tmp_path):
    test_root = tmp_path / "test"
    test_root.mkdir()
    for subject in MMLU_SUBJECTS:
        with (test_root / f"{subject}_test.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            csv.writer(handle).writerow(
                [f"Question for {subject}?", "first", "second", "third", "fourth", "B"]
            )

    examples = load_mmlu_test_examples(tmp_path)

    assert len(examples) == 57
    assert examples[0].subject == "abstract_algebra"
    assert examples[0].answer == "B"
    assert examples[0].choices == ("first", "second", "third", "fourth")


def test_load_mmlu_test_examples_rejects_invalid_answer(tmp_path):
    test_root = tmp_path / "test"
    test_root.mkdir()
    for subject in MMLU_SUBJECTS:
        answer = "E" if subject == "abstract_algebra" else "A"
        with (test_root / f"{subject}_test.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            csv.writer(handle).writerow(["Question?", "a", "b", "c", "d", answer])

    with pytest.raises(ValueError, match="invalid answer"):
        load_mmlu_test_examples(tmp_path)


def test_infer_lora_rank_uses_tensor_shapes_not_adapter_config():
    shapes = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": (32, 4096),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": (4096, 32),
        "base_model.model.layers.0.self_attn.v_proj.lora_A.weight": (32, 4096),
        "base_model.model.layers.0.self_attn.v_proj.lora_B.weight": (4096, 32),
    }

    assert infer_lora_rank(shapes) == 32

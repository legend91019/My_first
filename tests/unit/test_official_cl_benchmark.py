import json
from pathlib import Path
from types import SimpleNamespace

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.data.formatters import format_task, tokenize_official_prompt
from sfor_cl.data.official import (
    OFFICIAL_BENCHMARK_V2,
    OFFICIAL_BENCHMARK_V3,
    OFFICIAL_PROMPT_OLORA_LITERAL,
    OFFICIAL_PROMPT_QWEN_ENHANCED,
    OFFICIAL_TASK_SPECS,
    load_official_rows,
)
from sfor_cl.training import runner


def test_official_orders_use_semantic_task_names_and_labels() -> None:
    config = compose_paper_config(
        ["benchmark=official_cl_benchmark_v2", "benchmark.order=order_2"]
    )

    assert tuple(task.name for task in config.benchmark.tasks) == (
        "dbpedia",
        "amazon",
        "agnews",
        "yahoo",
    )
    assert config.benchmark.tasks[1].labels == (
        "very negative",
        "negative",
        "neutral",
        "positive",
        "very positive",
    )
    assert config.benchmark.tasks[0].test_samples == 200
    assert config.evaluation.decoding == "manifest_option_constrained_greedy"
    assert config.experiment.name == "faithful_standard_cl_v2"
    assert config.experiment.output_root == "runs/faithful_standard_cl_v2"
    assert config.experiment.protocol_hash == "official_cl_benchmark_v2"


def test_v1_history_keeps_its_original_order_and_free_generation() -> None:
    config = compose_paper_config(
        ["benchmark=official_cl_benchmark_v1", "benchmark.order=order_3"]
    )

    assert tuple(task.name for task in config.benchmark.tasks) == (
        "yahoo",
        "amazon",
        "agnews",
        "dbpedia",
    )
    assert config.evaluation.decoding == "free_greedy"
    assert config.experiment.name == "faithful_standard_cl_v1"


def test_v2_history_remains_a_constrained_200_row_diagnostic() -> None:
    config = compose_paper_config(
        [f"benchmark={OFFICIAL_BENCHMARK_V2}", "benchmark.order=order_1"]
    )

    assert all(task.test_samples == 200 for task in config.benchmark.tasks)
    assert config.benchmark.prompt_template == OFFICIAL_PROMPT_QWEN_ENHANCED
    assert config.evaluation.decoding == "manifest_option_constrained_greedy"
    assert config.experiment.name == "faithful_standard_cl_v2"
    assert config.experiment.output_root == "runs/faithful_standard_cl_v2"


def test_v3_uses_literal_prompt_free_generation_and_full_test_sets() -> None:
    config = compose_paper_config(
        [f"benchmark={OFFICIAL_BENCHMARK_V3}", "benchmark.order=order_1"]
    )

    assert all(task.test_samples == 7_600 for task in config.benchmark.tasks)
    assert all(task.metric == "official_exact_match" for task in config.benchmark.tasks)
    assert config.benchmark.prompt_template == OFFICIAL_PROMPT_OLORA_LITERAL
    assert config.evaluation.decoding == "free_greedy"
    assert config.experiment.name == "faithful_standard_cl_v3"
    assert config.experiment.output_root == "runs/faithful_standard_cl_v3"
    assert config.experiment.protocol_hash == OFFICIAL_BENCHMARK_V3


def test_v3_main_splits_do_not_require_legacy_prepared_data_lock(
    tmp_path: Path, monkeypatch
) -> None:
    config = compose_paper_config(
        [
            "experiment=revision/main",
            f"benchmark={OFFICIAL_BENCHMARK_V3}",
            "model=qwen3_4b_base",
            "method=seq_lora",
            "benchmark.order=order_1",
            "experiment.variant=main_outcomes",
        ]
    )
    labels = {task.name: task.labels[0] for task in config.benchmark.tasks}

    def official_rows(_root, task: str, _split: str, _limit: int):
        return [{"label": labels[task], "sentence": f"{task} example"}]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "load_official_rows", official_rows)

    train, test, validation = runner._load_splits(
        config, SimpleNamespace(pad_token_id=0)
    )

    assert tuple(train) == tuple(task.name for task in config.benchmark.tasks)
    assert tuple(test) == tuple(task.name for task in config.benchmark.tasks)
    assert validation is None


def test_official_prompt_contains_named_fields_and_options() -> None:
    example = format_task(
        "amazon",
        {
            "label": "positive",
            "sentence": "Title: Good\nText: Works well.",
        },
    )

    assert example.target == "positive"
    assert example.prompt == (
        "Task: SC\n"
        "Dataset: amazon\n"
        "Instruction: What is the sentiment of the following paragraph? "
        "Choose one from the option.\n"
        "Option: very negative, negative, neutral, positive, very positive\n"
        "Text: Title: Good\nText: Works well.\n"
        "Answer:"
    )


def test_official_prompt_truncation_preserves_header_and_answer_fields() -> None:
    class CharacterTokenizer:
        @staticmethod
        def __call__(text: str, *, add_special_tokens: bool) -> dict[str, list[int]]:
            prefix = [1] if add_special_tokens else []
            return {"input_ids": prefix + [ord(character) for character in text]}

    example = format_task(
        "amazon",
        {"label": "positive", "sentence": "x" * 1000},
    )
    tokens = tokenize_official_prompt(
        example.prompt,
        CharacterTokenizer(),
        max_tokens=320,
    )
    decoded = "".join(chr(token) for token in tokens if token != 1)

    assert len(tokens) == 320
    assert decoded.startswith("Task: SC\nDataset: amazon\nInstruction:")
    assert (
        "Option: very negative, negative, neutral, positive, very positive" in decoded
    )
    assert "\nText: " in decoded
    assert decoded.endswith("\nAnswer:")

def test_official_loader_limits_rows_and_rejects_unknown_labels(tmp_path: Path) -> None:
    task_root = tmp_path / "amazon"
    task_root.mkdir()
    (task_root / "labels.json").write_text(
        json.dumps(list(OFFICIAL_TASK_SPECS["amazon"].labels)), encoding="utf-8"
    )
    (task_root / "train.json").write_text(
        json.dumps(
            [
                {"label": "negative", "sentence": "a"},
                {"label": "positive", "sentence": "b"},
            ]
        ),
        encoding="utf-8",
    )

    assert len(load_official_rows(tmp_path, "amazon", "train", limit=1)) == 1

    (task_root / "train.json").write_text(
        json.dumps([{"label": "unknown", "sentence": "a"}]),
        encoding="utf-8",
    )
    try:
        load_official_rows(tmp_path, "amazon", "train")
    except ValueError as exc:
        assert "unknown label" in str(exc)
    else:
        raise AssertionError("unknown official label was accepted")

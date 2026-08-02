import hashlib
from pathlib import Path

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.data.formatters import format_task
from sfor_cl.data.official import (
    OFFICIAL_ASSET_BENCHMARK,
    OFFICIAL_BENCHMARK,
    OFFICIAL_DATA_ROOT,
    OFFICIAL_TASK_SPECS,
    load_official_rows,
    verify_official_asset,
)

ROOT = Path(__file__).resolve().parents[2]


def test_official_asset_manifest_and_content_hashes() -> None:
    manifest = verify_official_asset(ROOT / OFFICIAL_DATA_ROOT)
    assert manifest["benchmark"] == OFFICIAL_ASSET_BENCHMARK
    assert OFFICIAL_ASSET_BENCHMARK == "official_cl_benchmark_v1"
    assert OFFICIAL_BENCHMARK == "official_cl_benchmark_v2"
    assert set(manifest["tasks"]) == set(OFFICIAL_TASK_SPECS)
    for task, record in manifest["tasks"].items():
        assert tuple(record["labels"]) == OFFICIAL_TASK_SPECS[task].labels
        for split in ("train", "test", "dev"):
            file_record = record[split]
            path = ROOT / OFFICIAL_DATA_ROOT / file_record["path"]
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == file_record["sha256"]
            )
            rows = load_official_rows(
                ROOT / OFFICIAL_DATA_ROOT,
                task,
                split,
                file_record["limit"],
            )
            assert len(rows) == file_record["row_count"]
            assert rows[0]["label"] in OFFICIAL_TASK_SPECS[task].labels
            assert isinstance(rows[0]["sentence"], str)


def test_official_prompt_golden_fields_and_options() -> None:
    for task, spec in OFFICIAL_TASK_SPECS.items():
        row = load_official_rows(ROOT / OFFICIAL_DATA_ROOT, task, "train", 1)[0]
        prompt = format_task(task, row).prompt
        assert prompt.startswith(f"Task: {spec.category}\nDataset: {task}\n")
        assert "Instruction:" in prompt
        assert f"Option: {', '.join(spec.labels)}" in prompt
        assert f"Text: {row['sentence']}" in prompt
        assert prompt.endswith("\nAnswer:")


def test_official_orders_are_frozen() -> None:
    expected = {
        "order_1": ("dbpedia", "amazon", "yahoo", "agnews"),
        "order_2": ("dbpedia", "amazon", "agnews", "yahoo"),
        "order_3": ("yahoo", "amazon", "agnews", "dbpedia"),
    }
    for order, names in expected.items():
        config = compose_paper_config(
            [f"benchmark={OFFICIAL_BENCHMARK}", f"benchmark.order={order}"]
        )
        assert tuple(task.name for task in config.benchmark.tasks) == names
        assert config.trainer.max_input_length == 512
        assert config.evaluation.max_new_tokens == 50
        assert config.evaluation.decoding == "manifest_option_constrained_greedy"

import hashlib
from pathlib import Path

import pytest

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.data.formatters import format_task
from sfor_cl.data.official import (
    OFFICIAL_ASSET_BENCHMARK,
    OFFICIAL_BENCHMARK,
    OFFICIAL_BENCHMARK_V2,
    OFFICIAL_BENCHMARK_V3,
    OFFICIAL_DATA_ROOT,
    OFFICIAL_PROMPT_OLORA_LITERAL,
    OFFICIAL_TASK_SPECS,
    load_official_rows,
    verify_official_asset,
)

ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = ROOT / OFFICIAL_DATA_ROOT
requires_official_asset = pytest.mark.skipif(
    not (ASSET_ROOT / "manifest.json").is_file(),
    reason="official benchmark assets are prepared separately from the source release",
)


@requires_official_asset
def test_official_asset_manifest_and_content_hashes() -> None:
    manifest = verify_official_asset(ASSET_ROOT)
    assert manifest["benchmark"] == OFFICIAL_ASSET_BENCHMARK
    assert OFFICIAL_ASSET_BENCHMARK == "official_cl_benchmark_v1"
    assert OFFICIAL_BENCHMARK_V2 == "official_cl_benchmark_v2"
    assert OFFICIAL_BENCHMARK_V3 == "official_cl_benchmark_v3"
    assert OFFICIAL_BENCHMARK == OFFICIAL_BENCHMARK_V3
    assert set(manifest["tasks"]) == set(OFFICIAL_TASK_SPECS)
    for task, record in manifest["tasks"].items():
        assert tuple(record["labels"]) == OFFICIAL_TASK_SPECS[task].labels
        for split in ("train", "test", "dev"):
            file_record = record[split]
            path = ROOT / OFFICIAL_DATA_ROOT / file_record["path"]
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest() == file_record["sha256"]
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


@requires_official_asset
def test_official_literal_prompt_matches_official_collator_hashes() -> None:
    expected = {
        "dbpedia": "d6ed474950b73296ee3b475f008878997928a110e97e295b277d4ab2814ef079",
        "amazon": "3fd15e839142e495fa1270733e67442e14c7f76841eb7734352ace16c87461b8",
        "yahoo": "c6415cc701e8198e1b5e85a6fc43416ea4a767471d09b9ec2c2f4a34c9c254ae",
        "agnews": "8df46cff285c34c8e8e8fc8864f4343a7b90160c5c8f1798e8d8e34fbdbc6502",
    }
    for task, spec in OFFICIAL_TASK_SPECS.items():
        row = load_official_rows(ROOT / OFFICIAL_DATA_ROOT, task, "test", 1)[0]
        prompt = format_task(
            task, row, prompt_template=OFFICIAL_PROMPT_OLORA_LITERAL
        ).prompt
        assert prompt.startswith(f"Task:{spec.category}\nDataset:{task}\n")
        assert "Instruction:" not in prompt
        assert (
            "\nText: "
            not in prompt.removeprefix(f"Task:{spec.category}\nDataset:{task}\n").split(
                "\nOption:", 1
            )[0]
        )
        assert f"Option: {', '.join(spec.labels)} \n" in prompt
        assert prompt.endswith("\nAnswer:")
        assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == expected[task]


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
        assert config.evaluation.decoding == "free_greedy"
        assert all(task.test_samples == 7_600 for task in config.benchmark.tasks)

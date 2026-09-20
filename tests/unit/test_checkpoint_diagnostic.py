import json
from pathlib import Path

import pytest

from scripts.diagnose_official_checkpoint import (
    DIAGNOSTIC_SETTINGS,
    load_source_run,
    summarize_setting,
)


def _source_run(tmp_path: Path, *, benchmark: str = "official_cl_benchmark_v2") -> Path:
    run = tmp_path / "faithful_standard_cl_v2-s42-example"
    checkpoint = run / "stages" / "stage_04" / "training_state.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"immutable-checkpoint")
    (run / "resolved_config.yaml").write_text(
        json.dumps(
            {
                "seed": 42,
                "model": {"alias": "qwen3_4b_base"},
                "benchmark": {
                    "name": benchmark,
                    "order": "order_1",
                    "tasks": [
                        {"name": name}
                        for name in ("dbpedia", "amazon", "yahoo", "agnews")
                    ],
                },
                "method": {"name": "seq_lora"},
            }
        ),
        encoding="utf-8",
    )
    (run / "manifest.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )
    return run


def test_diagnostic_settings_isolate_decoding_then_test_size() -> None:
    assert [setting.name for setting in DIAGNOSTIC_SETTINGS] == [
        "constrained_200",
        "free_200",
        "free_7600",
    ]
    assert [setting.decoding for setting in DIAGNOSTIC_SETTINGS] == [
        "manifest_option_constrained_greedy",
        "free_greedy",
        "free_greedy",
    ]
    assert [setting.test_samples for setting in DIAGNOSTIC_SETTINGS] == [
        200,
        200,
        7_600,
    ]


def test_source_run_requires_complete_v2_seq_lora_and_hashes_checkpoint(
    tmp_path: Path,
) -> None:
    source = load_source_run(_source_run(tmp_path))

    assert source.seed == 42
    assert source.model == "qwen3_4b_base"
    assert source.tasks == ("dbpedia", "amazon", "yahoo", "agnews")
    assert source.checkpoint.name == "training_state.pt"
    assert len(source.checkpoint_sha256) == 64


def test_source_run_rejects_non_v2_protocol(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="v2"):
        load_source_run(_source_run(tmp_path, benchmark="official_cl_benchmark_v3"))


def test_setting_summary_reports_weighted_accuracy_and_illegal_rate() -> None:
    summary = summarize_setting(
        {
            "dbpedia": {"score": 0.5, "rows": 2, "illegal_labels": 1},
            "amazon": {"score": 0.75, "rows": 4, "illegal_labels": 0},
        }
    )

    assert summary == {
        "accuracy": pytest.approx(4 / 6),
        "illegal_labels": 1,
        "rows": 6,
        "illegal_label_rate": pytest.approx(1 / 6),
    }

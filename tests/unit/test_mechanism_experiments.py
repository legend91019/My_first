import hashlib
import json
from types import SimpleNamespace

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.revision_experiments import (
    MECHANISM_TRACE_METHODS,
    OLORA_COMPONENT_FAMILY_COMPLETION_METHODS,
    OLORA_COMPONENT_METHODS,
    PROJECTED_ABLATION_NEW_METHODS,
    PROJECTED_ABLATION_REUSE_METHODS,
    expand_mechanism_trace_v1,
    expand_olora_component_ablation_completion_v1,
    expand_olora_component_family_trace_completion_v1,
    expand_olora_component_ablation_v1,
    expand_olora_component_trace_v1,
    expand_olora_ablation_v1,
    expand_olora_ablation_v2,
    expand_projected_ablation_v1,
    expand_sfor_family_trace_v1,
)


def test_olora_component_trace_v1_is_a_two_method_two_task_cohort() -> None:
    cells = expand_olora_component_trace_v1()

    assert len(cells) == 6
    assert {cell.method for cell in cells} == set(OLORA_COMPONENT_METHODS)
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.variant for cell in cells} == {"olora_component_trace_v1"}
    assert all("experiment.max_tasks=2" in cell.overrides for cell in cells)
    assert all("probe.every_optimizer_steps=10" in cell.overrides for cell in cells)
    assert all("olora_component_trace_v1_20260825" in cell.command() for cell in cells)


def test_olora_component_ablation_v1_is_a_two_method_full_sequence_cohort() -> None:
    cells = expand_olora_component_ablation_v1()

    assert len(cells) == 6
    assert {cell.method for cell in cells} == set(OLORA_COMPONENT_METHODS)
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.variant for cell in cells} == {"olora_component_ablation_v1"}
    assert all("experiment.max_tasks=2" not in cell.overrides for cell in cells)
    assert all("probe.every_optimizer_steps=10" in cell.overrides for cell in cells)
    assert all("olora_component_ablation_v1_20260825" in cell.command() for cell in cells)


def test_olora_component_family_completion_is_six_cell_isolated_trace() -> None:
    cells = expand_olora_component_family_trace_completion_v1()

    assert len(cells) == 6
    assert {cell.method for cell in cells} == set(
        OLORA_COMPONENT_FAMILY_COMPLETION_METHODS
    )
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.variant for cell in cells} == {
        "olora_component_trace_v1"
    }
    assert {cell.recipe for cell in cells} == {
        "olora_component_family_trace_completion_v1"
    }
    assert all("experiment.max_tasks=2" in cell.overrides for cell in cells)
    assert all("method.alpha=32" in cell.overrides for cell in cells)
    assert all("method.dropout=0.1" in cell.overrides for cell in cells)
    assert all("probe.every_optimizer_steps=10" in cell.overrides for cell in cells)
    assert all(
        "olora_component_family_trace_completion_v1_20260827" in cell.command()
        for cell in cells
    )
    assert len({cell.cell_id for cell in cells}) == 6


def test_olora_component_ablation_completion_is_six_cell_full_sequence() -> None:
    cells = expand_olora_component_ablation_completion_v1()

    assert len(cells) == 6
    assert {cell.method for cell in cells} == {
        "olora",
        "bod_olora",
    }
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.variant for cell in cells} == {
        "olora_component_ablation_v1"
    }
    assert {cell.recipe for cell in cells} == {
        "olora_component_ablation_completion_v1"
    }
    assert all("experiment.max_tasks=2" not in cell.overrides for cell in cells)
    assert all("method.alpha=32" in cell.overrides for cell in cells)
    assert all("method.dropout=0.1" in cell.overrides for cell in cells)
    assert all("probe.every_optimizer_steps=10" in cell.overrides for cell in cells)
    assert all(
        "olora_component_ablation_completion_v1_20260827" in cell.command()
        for cell in cells
    )
    assert len({cell.cell_id for cell in cells}) == 6
from scripts.run_revision_slice import prepare_execution_cells
from sfor_cl.runtime.validation_selection import load_deployment_identity
from sfor_cl.training.runner import detach_mechanism_feature_hooks


def test_mechanism_feature_hooks_are_detached_before_task1_evaluation() -> None:
    class Collector:
        def __init__(self) -> None:
            self.removed = False

        def remove_hooks(self) -> None:
            self.removed = True

    collector = Collector()
    context = SimpleNamespace(
        task_index=0,
        method_data={"feature_collector": collector},
    )

    detach_mechanism_feature_hooks(context, object())

    assert collector.removed is True


def test_mechanism_trace_v1_is_exactly_five_methods_three_seeds() -> None:
    cells = expand_mechanism_trace_v1()

    assert len(cells) == 15
    assert {cell.method for cell in cells} == set(MECHANISM_TRACE_METHODS)
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.variant for cell in cells} == {"mechanism_trace_v1"}
    assert all("experiment.max_tasks=2" in cell.overrides for cell in cells)
    assert len({cell.cell_id for cell in cells}) == 15


def test_mechanism_trace_v1_excludes_projected_bsr() -> None:
    cells = expand_mechanism_trace_v1()

    assert "bod_projected_lora" not in {cell.method for cell in cells}
    assert "projected_lora_bsr" not in {cell.method for cell in cells}


def test_projected_ablation_runs_only_two_missing_factorial_variants() -> None:
    cells = expand_projected_ablation_v1()

    assert len(cells) == 6
    assert {cell.method for cell in cells} == set(PROJECTED_ABLATION_NEW_METHODS)
    assert PROJECTED_ABLATION_REUSE_METHODS == ("projected_lora", "sfor")
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.variant for cell in cells} == {"projected_ablation_v1"}
    assert all("probe.every_optimizer_steps=10" in cell.overrides for cell in cells)
    assert len({cell.cell_id for cell in cells}) == 6


def test_sfor_family_trace_v1_is_exactly_twelve_new_cells() -> None:
    cells = expand_sfor_family_trace_v1()

    assert len(cells) == 12
    assert {cell.method for cell in cells} == {
        "projected_lora",
        "projected_lora_wrp",
        "projected_lora_freeze_b",
        "sfor",
    }
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.variant for cell in cells} == {"sfor_family_trace_v1"}
    assert {cell.recipe for cell in cells} == {"sfor_family_trace_v1"}
    assert len({cell.cell_id for cell in cells}) == 12
    assert all("experiment.max_tasks=2" in cell.overrides for cell in cells)
    assert all("method.alpha=32" in cell.overrides for cell in cells)
    assert all("method.dropout=0.1" in cell.overrides for cell in cells)
    assert all(
        "/diskd/znsoft/sfor_runs/sfor_family_trace_v1_20260828" in cell.command()
        for cell in cells
    )


def test_sfor_family_trace_v1_uses_mechanism_completion_artifacts() -> None:
    cells = expand_sfor_family_trace_v1()
    assert all(cell.variant == "sfor_family_trace_v1" for cell in cells)


def test_sfor_family_trace_v1_has_a_tracked_yaml_contract_and_runner() -> None:
    from pathlib import Path

    root = Path(__file__).parents[2]
    config = root / "configs/experiment/revision/sfor_family_trace_v1.yaml"
    runner = root / "scripts/run_sfor_family_trace_v1.py"
    assert config.is_file()
    assert runner.is_file()
    text = config.read_text(encoding="utf-8")
    assert "methods: [projected_lora, projected_lora_wrp, projected_lora_freeze_b, sfor]" in text
    assert "output_root: /diskd/znsoft/sfor_runs/sfor_family_trace_v1_20260828" in text


def test_sfor_family_cells_compose_to_the_recorded_v3_protocol() -> None:
    for cell in expand_sfor_family_trace_v1():
        config = compose_paper_config(cell.command().split()[4:])
        assert config.model.alias == "qwen3_8b_base"
        assert config.benchmark.name == "official_cl_benchmark_v3"
        assert config.benchmark.order == "order_1"
        assert config.experiment.max_tasks == 2
        assert config.method.rank == 8
        assert config.method.alpha == 32
        assert config.method.dropout == 0.1
        assert config.probe.every_optimizer_steps == 10
        assert config.probe.anchor_samples == 512
        assert config.probe.logit_anchor_samples == 512
        assert config.probe.analysis_seed == 1729
        assert config.probe.batch_size == 2
        assert config.probe.trace_task_index == 1
def test_new_paper_cohorts_never_schedule_projected_bsr() -> None:
    methods = {
        cell.method
        for cell in (*expand_mechanism_trace_v1(), *expand_projected_ablation_v1())
    }

    assert "bod_projected_lora" not in methods
    assert "projected_lora_bsr" not in methods


def test_olora_ablation_adds_only_wrp_only_cells() -> None:
    cells = expand_olora_ablation_v1()

    assert len(cells) == 3
    assert {cell.method for cell in cells} == {"olora_wrp_only"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.variant for cell in cells} == {"olora_ablation_v1"}

    config = compose_paper_config(cells[0].command().split()[4:])
    assert config.method.orthogonality_weight == 0.5


def test_olora_ablation_execution_uses_deployment_identity(tmp_path) -> None:
    cells = expand_olora_ablation_v1()
    deployment = tmp_path / "DEPLOYMENT.json"
    payload_file = tmp_path / "payload.txt"
    payload_file.write_text("payload", encoding="utf-8")
    tracked = [{
        "path": "payload.txt",
        "git_blob": "c",
        "sha256": hashlib.sha256(b"payload").hexdigest(),
        "size": 7,
    }]
    manifest_hash = hashlib.sha256(
        json.dumps(tracked, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    deployment.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "commit_sha": "c" * 40,
                "tree_sha": "d" * 40,
                "archive_sha256": "a" * 64,
                "tracked_file_manifest_sha256": manifest_hash,
                "tracked_files": tracked,
            }
        ),
        encoding="utf-8",
    )

    prepared = prepare_execution_cells(
        "olora_ablation_v1", cells, tmp_path / "missing-lock.json", deployment
    )

    assert all(
        f'experiment.deployment_commit="{"c" * 40}"' in cell.command()
        for cell in prepared
    )

    component_prepared = prepare_execution_cells(
        "olora_component_trace_v1",
        expand_olora_component_trace_v1(),
        tmp_path / "missing-lock.json",
        deployment,
    )
    assert all(
        f'experiment.deployment_commit="{"c" * 40}"' in cell.command()
        for cell in component_prepared
    )

    completion_prepared = prepare_execution_cells(
        "olora_component_family_trace_completion_v1",
        expand_olora_component_family_trace_completion_v1(),
        tmp_path / "missing-lock.json",
        deployment,
    )
    assert all(
        f'experiment.deployment_commit="{"c" * 40}"' in cell.command()
        for cell in completion_prepared
    )


def test_olora_ablation_v2_has_two_six_cell_methods_and_new_root() -> None:
    cells = expand_olora_ablation_v2()
    assert len(cells) == 6
    assert {cell.method for cell in cells} == {"olora_wrp_only", "olora_bsr_no_wrp"}
    assert {cell.seed for cell in cells} == {38, 42, 2026}
    assert {cell.variant for cell in cells} == {"olora_ablation_v2"}
    assert all("/diskd/znsoft/sfor_runs/olora_ablation_v3_20260821" in cell.command() for cell in cells)

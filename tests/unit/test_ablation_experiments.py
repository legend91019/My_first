from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.revision_experiments import (
    RANK_ABLATION_METHODS,
    SCALING_ABLATION_METHODS,
    expand_qwen3_scaling_v1,
    expand_rank_ablation_v1,
)
from sfor_cl.training.runner import should_record_probe


def test_rank_ablation_is_faithful_four_task_factorial() -> None:
    cells = expand_rank_ablation_v1()
    assert len(cells) == 60
    assert {cell.model for cell in cells} == {"qwen3_8b_base"}
    assert {cell.method for cell in cells} == set(RANK_ABLATION_METHODS)
    assert {cell.rank for cell in cells} == {4, 8, 16, 32}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.variant for cell in cells} == {"rank_ablation_v1"}
    for cell in cells:
        config = compose_paper_config(cell.command().split()[4:])
        assert config.method.rank == cell.rank
        assert config.method.alpha == cell.rank * 4
        assert config.probe.enabled is True


def test_qwen3_scaling_is_fixed_rank_family_factorial() -> None:
    cells = expand_qwen3_scaling_v1()
    assert len(cells) == 75
    assert {cell.model for cell in cells} == {
        "qwen3_0_6b_base", "qwen3_1_7b_base", "qwen3_4b_base",
        "qwen3_8b_base", "qwen3_14b_base",
    }
    assert {cell.method for cell in cells} == set(SCALING_ABLATION_METHODS)
    assert {cell.rank for cell in cells} == {8}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.variant for cell in cells} == {"qwen3_scaling_v1"}
    for cell in cells:
        config = compose_paper_config(cell.command().split()[4:])
        assert config.method.rank == 8
        assert config.method.alpha == 32
        assert config.benchmark.tasks[0].train_samples == 10_000
        assert all(task.test_samples == 7_600 for task in config.benchmark.tasks)


def test_endpoint_probe_is_recorded_off_interval() -> None:
    assert should_record_probe(625, 50, is_task_endpoint=True)
    assert not should_record_probe(625, 50, is_task_endpoint=False)

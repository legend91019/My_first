from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.revision_experiments import (
    RANK_ABLATION_METHODS,
    SCALING_ABLATION_METHODS,
    expand_qwen3_scaling_v1,
    expand_rank_ablation_v1,
    expand_second_backbone_order1_v2,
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
        assert config.trainer.scheduler == "constant"
        assert config.benchmark.tasks[0].train_samples == 10_000
        assert all(task.test_samples == 7_600 for task in config.benchmark.tasks)


def test_endpoint_probe_is_recorded_off_interval() -> None:
    assert should_record_probe(625, 50, is_task_endpoint=True)
    assert not should_record_probe(625, 50, is_task_endpoint=False)


def test_second_backbone_order1_v2_is_exactly_fifteen_cells() -> None:
    cells = expand_second_backbone_order1_v2()
    assert len(cells) == 15
    assert {cell.model for cell in cells} == {"mistral_7b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}
    assert {cell.method for cell in cells} == {
        "seq_lora",
        "olora",
        "olora_hard_only",
        "projected_lora",
        "sfor",
    }
    for cell in cells:
        config = compose_paper_config(cell.command().split()[4:])
        assert config.method.rank == 8
        assert config.method.alpha == 32
        assert config.model.alias == "mistral_7b_base"
        assert config.model.quantization == "none"
        assert config.trainer.precision == "bf16"
        assert config.benchmark.name == "official_cl_benchmark_v3"
        assert config.benchmark.prompt_template == "olora_literal_v1"
        assert [task.name for task in config.benchmark.tasks] == [
            "dbpedia",
            "amazon",
            "yahoo",
            "agnews",
        ]
        assert [task.train_samples for task in config.benchmark.tasks] == [
            10_000,
            5_000,
            10_000,
            4_000,
        ]
        assert {task.test_samples for task in config.benchmark.tasks} == {7_600}
        assert config.evaluation.decoding == "free_greedy"
        assert len(config.benchmark.tasks) == 4
        assert config.probe.enabled is False
        assert config.experiment.stage_evaluation is True
        assert cell.namespace == "revision"
        assert cell.recipe == "second_backbone_order1_v2"
        assert cell.variant == "mistral_unquantized_official_order1_v2"
        assert cell.artifacts == ("mistral_unquantized_official_order1_v2",)
        assert "method.bsr_effective_weight=0.0" not in cell.overrides

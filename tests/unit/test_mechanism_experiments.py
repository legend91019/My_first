from sfor_cl.runtime.revision_experiments import (
    MECHANISM_TRACE_METHODS,
    PROJECTED_ABLATION_NEW_METHODS,
    PROJECTED_ABLATION_REUSE_METHODS,
    expand_mechanism_trace_v1,
    expand_projected_ablation_v1,
)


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


def test_new_paper_cohorts_never_schedule_projected_bsr() -> None:
    methods = {
        cell.method
        for cell in (*expand_mechanism_trace_v1(), *expand_projected_ablation_v1())
    }

    assert "bod_projected_lora" not in methods
    assert "projected_lora_bsr" not in methods

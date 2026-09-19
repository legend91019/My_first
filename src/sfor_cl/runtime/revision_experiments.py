import itertools

from sfor_cl.runtime.experiments import PAPER_SEEDS, ExperimentCell
from sfor_cl.runtime.validation_selection import VALIDATION_GRIDS

QWEN3_DENSE_SCALING = (
    "qwen3_0_6b_base",
    "qwen3_1_7b_base",
    "qwen3_4b_base",
    "qwen3_8b_base",
    "qwen3_14b_base",
)
QWEN3_DENSE_RELATIVE_RANKS = (
    ("qwen3_0_6b_base", 4),
    ("qwen3_1_7b_base", 6),
    ("qwen3_4b_base", 8),
    ("qwen3_8b_base", 13),
    ("qwen3_14b_base", 16),
)
MAIN_METHODS = (
    "seq_lora",
    "inc_lora",
    "replay_5pct",
    "lwf",
    "ewc",
    "projected_lora",
    "olora",
    "n_lora",
    "sd_lora",
    "inflora",
    "gorp",
    "sfor",
    "mature_sfor",
    "olora_bsr",
    "sd_lora_bsr",
)
RANK_ABLATION_METHODS = (
    "seq_lora",
    "projected_lora",
    "sfor",
    "olora",
    "bod_olora",
)
SCALING_ABLATION_METHODS = RANK_ABLATION_METHODS
SECOND_BACKBONE_METHODS = (
    "seq_lora",
    "olora",
    "olora_hard_only",
    "projected_lora",
    "sfor",
)
FAITHFUL_MAIN_MODELS = ("qwen3_4b_base", "qwen3_8b_base")
FAITHFUL_MAIN_ORDERS = ("order_1", "order_2", "order_3")
FAITHFUL_MAIN_BENCHMARK = "official_cl_benchmark_v3"

MECHANISM_TRACE_METHODS = (
    "projected_lora",
    "sfor",
    "olora",
    "olora_wrp_only",
    "olora_bsr",
)
PROJECTED_ABLATION_NEW_METHODS = (
    "projected_lora_wrp",
    "projected_lora_freeze_b",
)
PROJECTED_ABLATION_REUSE_METHODS = ("projected_lora", "sfor")

OLORA_ABLATION_METHODS = ("olora_wrp_only",)
OLORA_ABLATION_V2_METHODS = ("olora_wrp_only", "olora_bsr_no_wrp")
OLORA_BSR_CLEAN_METHODS = ("olora_bsr_clean",)
OLORA_COMPONENT_METHODS = (
    "olora_hard_only",
    "olora_effective_only",
)
OLORA_COMPONENT_FAMILY_COMPLETION_METHODS = (
    "olora",
    "bod_olora",
)
OLORA_HARD_NESTED_METHODS = (
    "olora_retraction_only",
    "olora_retraction_projection",
)
SFOR_FAMILY_TRACE_METHODS = (
    "projected_lora",
    "projected_lora_wrp",
    "projected_lora_freeze_b",
    "sfor",
)

TASK_BLOCK_METHODS = (
    "inc_lora",
    "olora",
    "n_lora",
    "sd_lora",
    "inflora",
    "olora_bsr",
    "sd_lora_bsr",
)


def _grid(
    recipe: str,
    artifact: str,
    *,
    models: tuple[str, ...],
    benchmarks: tuple[str, ...],
    methods: tuple[str, ...],
    seeds: tuple[int | None, ...] = PAPER_SEEDS,
    ranks: tuple[int, ...] = (8,),
    orders: tuple[str, ...] = ("canonical",),
    variants: tuple[str, ...] = ("default",),
    overrides: tuple[str, ...] = (),
) -> tuple[ExperimentCell, ...]:
    return tuple(
        ExperimentCell(
            recipe=recipe,
            model=model,
            benchmark=benchmark,
            method=method,
            seed=seed,
            rank=rank,
            order=order,
            variant=variant,
            artifacts=(artifact,),
            namespace="revision",
            overrides=overrides,
        )
        for model, benchmark, method, seed, rank, order, variant in itertools.product(
            models, benchmarks, methods, seeds, ranks, orders, variants
        )
    )


def _paired_rank_grid(
    recipe: str,
    artifact: str,
    *,
    model_ranks: tuple[tuple[str, int], ...],
    benchmarks: tuple[str, ...],
    methods: tuple[str, ...],
    seeds: tuple[int, ...] = PAPER_SEEDS,
) -> tuple[ExperimentCell, ...]:
    return tuple(
        ExperimentCell(
            recipe=recipe,
            model=model,
            benchmark=benchmark,
            method=method,
            seed=seed,
            rank=rank,
            artifacts=(artifact,),
            namespace="revision",
        )
        for (model, rank), benchmark, method, seed in itertools.product(
            model_ranks, benchmarks, methods, seeds
        )
    )


def _validation_grid() -> tuple[ExperimentCell, ...]:
    aliases = {"cl_kd_weight": "cl_lora_kd_weight"}
    cells: list[ExperimentCell] = []
    for method, candidates in VALIDATION_GRIDS.items():
        for candidate in candidates:
            overrides = tuple(
                f"method.{aliases.get(name, name)}={value}"
                for name, value in sorted(candidate.items())
            )
            cells.append(
                ExperimentCell(
                    recipe="baseline_validation",
                    model="qwen3_4b_base",
                    benchmark=FAITHFUL_MAIN_BENCHMARK,
                    method=method,
                    seed=42,
                    order="order_1",
                    variant="validation_only",
                    artifacts=("revision_baseline_validation",),
                    namespace="revision",
                    overrides=overrides,
                )
            )
    return tuple(cells)


def expand_mechanism_trace_v1() -> tuple[ExperimentCell, ...]:
    return _grid(
        "mechanism_trace_v1",
        "standard_cl_mechanism_trace_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=MECHANISM_TRACE_METHODS,
        orders=("order_1",),
        variants=("mechanism_trace_v1",),
        overrides=(
            "experiment.max_tasks=2",
            "experiment.output_root=/diskd/znsoft/sfor_runs/mechanism_trace_v1_20260819",
            "probe.every_optimizer_steps=10",
            "probe.anchor_samples=512",
            "probe.logit_anchor_samples=512",
            "probe.analysis_seed=1729",
            "probe.batch_size=2",
            "probe.trace_task_index=1",
        ),
    )


def expand_projected_ablation_v1() -> tuple[ExperimentCell, ...]:
    return _grid(
        "projected_ablation_v1",
        "standard_cl_projected_ablation_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=PROJECTED_ABLATION_NEW_METHODS,
        orders=("order_1",),
        variants=("projected_ablation_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/projected_ablation_v1_20260819",
            "probe.every_optimizer_steps=10",
            "probe.anchor_samples=512",
            "probe.logit_anchor_samples=512",
            "probe.analysis_seed=1729",
            "probe.batch_size=2",
            "probe.trace_task_index=1",
        ),
    )


def expand_olora_ablation_v1() -> tuple[ExperimentCell, ...]:
    return _grid(
        "olora_ablation_v1",
        "standard_cl_olora_ablation_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_ABLATION_METHODS,
        orders=("order_1",),
        variants=("olora_ablation_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/olora_ablation_v1_20260820",
            "probe.every_optimizer_steps=10",
            "probe.anchor_samples=512",
            "probe.logit_anchor_samples=512",
            "probe.analysis_seed=1729",
            "probe.batch_size=2",
            "probe.trace_task_index=1",
        ),
    )


def expand_olora_ablation_v2() -> tuple[ExperimentCell, ...]:
    return _grid(
        "olora_ablation_v2",
        "standard_cl_olora_ablation_v2",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_ABLATION_V2_METHODS,
        orders=("order_1",),
        variants=("olora_ablation_v2",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/olora_ablation_v3_20260821",
        ),
    )


def expand_olora_bsr_clean_v1() -> tuple[ExperimentCell, ...]:
    """Single-seed clean O-LoRA+BSR extension; isolated from the main table."""
    return _grid(
        "olora_bsr_clean_v1",
        "standard_cl_olora_bsr_clean_v1",
        models=FAITHFUL_MAIN_MODELS,
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_BSR_CLEAN_METHODS,
        seeds=(42,),
        orders=FAITHFUL_MAIN_ORDERS,
        variants=("olora_bsr_clean_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/olora_bsr_clean_v1_20260824",
        ),
    )


def _olora_component_probe_overrides(output_root: str) -> tuple[str, ...]:
    return (
        f"experiment.output_root={output_root}",
        "probe.every_optimizer_steps=10",
        "probe.anchor_samples=512",
        "probe.logit_anchor_samples=512",
        "probe.analysis_seed=1729",
        "probe.batch_size=2",
        "probe.trace_task_index=1",
    )


def expand_olora_component_trace_v1() -> tuple[ExperimentCell, ...]:
    """Two-task mechanism cohort for the four O-LoRA component groups."""
    return _grid(
        "olora_component_trace_v1",
        "standard_cl_olora_component_trace_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_COMPONENT_METHODS,
        orders=("order_1",),
        variants=("olora_component_trace_v1",),
        overrides=(
            "experiment.max_tasks=2",
            *_olora_component_probe_overrides(
                "/diskd/znsoft/sfor_runs/olora_component_trace_v1_20260825"
            ),
        ),
    )


def expand_olora_component_family_trace_completion_v1() -> tuple[ExperimentCell, ...]:
    """Missing O-LoRA family trace cells; isolated from the original cohort."""
    return _grid(
        "olora_component_family_trace_completion_v1",
        "standard_cl_olora_component_family_trace_completion_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_COMPONENT_FAMILY_COMPLETION_METHODS,
        orders=("order_1",),
        variants=("olora_component_trace_v1",),
        overrides=(
            "experiment.max_tasks=2",
            "method.alpha=32",
            "method.dropout=0.1",
            *_olora_component_probe_overrides(
                "/diskd/znsoft/sfor_runs/olora_component_family_trace_completion_v1_20260827"
            ),
        ),
    )


def expand_olora_component_ablation_completion_v1() -> tuple[ExperimentCell, ...]:
    """Missing full-sequence O-LoRA family cells in a fresh namespace."""
    return _grid(
        "olora_component_ablation_completion_v1",
        "standard_cl_olora_component_ablation_completion_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_COMPONENT_FAMILY_COMPLETION_METHODS,
        orders=("order_1",),
        variants=("olora_component_ablation_v1",),
        overrides=(
            "method.alpha=32",
            "method.dropout=0.1",
            *_olora_component_probe_overrides(
                "/diskd/znsoft/sfor_runs/olora_component_ablation_completion_v1_20260827"
            ),
        ),
    )


def expand_olora_component_ablation_v1() -> tuple[ExperimentCell, ...]:
    """Full four-task component ablation with the shared trace contract."""
    return _grid(
        "olora_component_ablation_v1",
        "standard_cl_olora_component_ablation_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_COMPONENT_METHODS,
        orders=("order_1",),
        variants=("olora_component_ablation_v1",),
        overrides=_olora_component_probe_overrides(
            "/diskd/znsoft/sfor_runs/olora_component_ablation_v1_20260825"
        ),
    )


def _olora_hard_protection_overrides(
    output_root: str | None = None,
) -> tuple[str, ...]:
    output_override = (
        (f"experiment.output_root={output_root}",) if output_root is not None else ()
    )
    return output_override + (
        "experiment.stage_evaluation=false",
        "method.bsr_effective_weight=0.0",
        "probe.enabled=false",
    )


def expand_olora_hard_protection_v1() -> tuple[ExperimentCell, ...]:
    """Order-2/3 hard completion plus the Order-1 nested hard ablation."""
    output_root = "/diskd/znsoft/sfor_runs/olora_hard_protection_v1_20260906"
    return _grid(
        "olora_hard_protection_v1",
        "standard_cl_olora_hard_protection_main_completion_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=("olora_hard_only",),
        orders=("order_2", "order_3"),
        variants=("hard_protection_main_completion_v1",),
        overrides=_olora_hard_protection_overrides(output_root),
    ) + _grid(
        "olora_hard_protection_v1",
        "standard_cl_olora_hard_protection_nested_ablation_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=OLORA_HARD_NESTED_METHODS,
        orders=("order_1",),
        variants=("hard_protection_nested_ablation_v1",),
        overrides=_olora_hard_protection_overrides(output_root),
    )


def expand_qwen3_mmlu_hard_training_v1() -> tuple[ExperimentCell, ...]:
    """Train the three final adapters used by the isolated MMLU evaluation."""
    return _grid(
        "qwen3_mmlu_hard_training_v1",
        "qwen3_mmlu_hard_training_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=("olora_hard_only",),
        orders=("order_1",),
        variants=("qwen3_mmlu_hard_training_v1",),
        overrides=_olora_hard_protection_overrides(),
    )


def expand_olora_hard_protection_bridge_v1() -> tuple[ExperimentCell, ...]:
    """Cheap two-task bridge that exercises retraction/projection/WRP."""
    return _grid(
        "olora_hard_protection_bridge_v1",
        "olora_hard_protection_bridge_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=("olora_hard_only",),
        seeds=(42,),
        orders=("order_2",),
        variants=("hard_protection_bridge_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/olora_hard_protection_bridge_v1_20260906",
            "experiment.max_tasks=2",
            "experiment.train_sample_cap=64",
            "experiment.test_sample_cap=32",
            "experiment.stage_evaluation=false",
            "method.bsr_effective_weight=0.0",
            "probe.enabled=false",
        ),
    )


def expand_sfor_family_trace_v1() -> tuple[ExperimentCell, ...]:
    """Task-1-to-Task-2 mechanism trace for the Projected/SFOR family."""
    return _grid(
        "sfor_family_trace_v1",
        "sfor_family_trace_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=SFOR_FAMILY_TRACE_METHODS,
        orders=("order_1",),
        variants=("sfor_family_trace_v1",),
        overrides=(
            "experiment.max_tasks=2",
            "method.alpha=32",
            "method.dropout=0.1",
            *_olora_component_probe_overrides(
                "/diskd/znsoft/sfor_runs/sfor_family_trace_v1_20260828"
            ),
        ),
    )


def expand_rank_ablation_v1() -> tuple[ExperimentCell, ...]:
    """Faithful Qwen3-8B rank cohort; endpoint probes are retained."""
    cells = _grid(
        "rank_ablation_v1",
        "standard_cl_rank_ablation_v1",
        models=("qwen3_8b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=RANK_ABLATION_METHODS,
        ranks=(4, 8, 16, 32),
        orders=("order_1",),
        variants=("rank_ablation_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/rank_ablation_v1",
            "probe.every_optimizer_steps=50",
            "probe.anchor_samples=256",
            "probe.logit_anchor_samples=256",
            "probe.analysis_seed=1729",
        ),
    )
    return tuple(
        ExperimentCell(
            recipe=cell.recipe,
            model=cell.model,
            benchmark=cell.benchmark,
            method=cell.method,
            seed=cell.seed,
            epochs=cell.epochs,
            rank=cell.rank,
            order=cell.order,
            variant=cell.variant,
            artifacts=cell.artifacts,
            namespace=cell.namespace,
            overrides=cell.overrides + (f"method.alpha={cell.rank * 4}",),
        )
        for cell in cells
    )


def expand_qwen3_scaling_v1() -> tuple[ExperimentCell, ...]:
    """Fixed-rank Qwen3 family scaling cohort with complete Standard CL."""
    return _grid(
        "qwen3_scaling_v1",
        "standard_cl_qwen3_scaling_v1",
        models=(
            "qwen3_0_6b_base",
            "qwen3_1_7b_base",
            "qwen3_4b_base",
            "qwen3_8b_base",
            "qwen3_14b_base",
        ),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=SCALING_ABLATION_METHODS,
        ranks=(8,),
        orders=("order_1",),
        variants=("qwen3_scaling_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/qwen3_scaling_v1",
            "probe.every_optimizer_steps=50",
            "probe.anchor_samples=256",
            "probe.logit_anchor_samples=256",
            "probe.analysis_seed=1729",
        ),
    )


def expand_second_backbone_order1_v1() -> tuple[ExperimentCell, ...]:
    """Legacy 4-bit Mistral comparison; retained for historical results only."""
    return _grid(
        "second_backbone_order1_v1",
        "standard_cl_second_backbone_order1_v1",
        models=("mistral_7b_base",),
        benchmarks=("standard_cl_4",),
        methods=SECOND_BACKBONE_METHODS,
        orders=("order_1",),
        variants=("second_backbone_order1_v1",),
        overrides=(
            "experiment.output_root=/diskd/znsoft/sfor_runs/second_backbone_order1_v1",
            "experiment.stage_evaluation=false",
            "model.quantization=4bit",
            "method.bsr_effective_weight=0.0",
            "method.alpha=32",
            "method.dropout=0.1",
            "trainer.scheduler=constant",
            "trainer.max_input_length=512",
            "evaluation.max_new_tokens=50",
            "probe.enabled=false",
        ),
    )


def expand_second_backbone_order1_v2() -> tuple[ExperimentCell, ...]:
    """Frozen 15-cell unquantized Mistral comparison."""
    return _grid(
        "second_backbone_order1_v2",
        "mistral_unquantized_official_order1_v2",
        models=("mistral_7b_base",),
        benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
        methods=SECOND_BACKBONE_METHODS,
        orders=("order_1",),
        variants=("mistral_unquantized_official_order1_v2",),
        overrides=(
            "model.quantization=none",
            "experiment.stage_evaluation=true",
            "method.alpha=32",
            "method.dropout=0.1",
            "trainer.precision=bf16",
            "trainer.epochs=1",
            "trainer.micro_batch_size=1",
            "trainer.gradient_accumulation_steps=8",
            "trainer.learning_rate=0.0001",
            "trainer.weight_decay=0.0",
            "trainer.scheduler=constant",
            "trainer.max_input_length=512",
            "evaluation.max_new_tokens=50",
            "evaluation.batch_size=4",
            "evaluation.decoding=free_greedy",
            "probe.enabled=false",
        ),
    )


def _recipes() -> dict[str, tuple[ExperimentCell, ...]]:
    return {
        "pilot": _grid(
            "pilot",
            "revision_pilot",
            models=("qwen3_0_6b_base",),
            benchmarks=("standard_cl_4",),
            methods=("seq_lora", "sfor", "mature_sfor"),
            seeds=(42,),
        ),
        "screening": _grid(
            "screening",
            "revision_screening",
            models=("qwen3_4b_base",),
            benchmarks=("standard_cl_4",),
            methods=MAIN_METHODS,
            orders=("order_1",),
            seeds=(42,),
        ),
        "main": _grid(
            "main",
            "revision_main_table",
            models=FAITHFUL_MAIN_MODELS,
            benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
            methods=MAIN_METHODS,
            orders=FAITHFUL_MAIN_ORDERS,
            variants=("main_outcomes",),
        ),
        "baseline_validation": _validation_grid(),
        "mechanism_trace_v1": expand_mechanism_trace_v1(),
        "projected_ablation_v1": expand_projected_ablation_v1(),
        "olora_ablation_v1": expand_olora_ablation_v1(),
        "olora_ablation_v2": expand_olora_ablation_v2(),
        "olora_bsr_clean_v1": expand_olora_bsr_clean_v1(),
        "olora_component_trace_v1": expand_olora_component_trace_v1(),
        "olora_component_family_trace_completion_v1": (
            expand_olora_component_family_trace_completion_v1()
        ),
        "olora_component_ablation_completion_v1": (
            expand_olora_component_ablation_completion_v1()
        ),
        "olora_component_ablation_v1": expand_olora_component_ablation_v1(),
        "olora_hard_protection_v1": expand_olora_hard_protection_v1(),
        "qwen3_mmlu_hard_training_v1": expand_qwen3_mmlu_hard_training_v1(),
        "olora_hard_protection_bridge_v1": (
            expand_olora_hard_protection_bridge_v1()
        ),
        "sfor_family_trace_v1": expand_sfor_family_trace_v1(),
        "rank_ablation_v1": expand_rank_ablation_v1(),
        "qwen3_scaling_v1": expand_qwen3_scaling_v1(),
        "second_backbone_order1_v1": expand_second_backbone_order1_v1(),
        "second_backbone_order1_v2": expand_second_backbone_order1_v2(),
        "fixed_total_rank": (
            _grid(
                "fixed_total_rank",
                "revision_fixed_total_rank",
                models=("qwen3_4b_base", "qwen3_8b_base"),
                benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
                methods=TASK_BLOCK_METHODS,
                ranks=(2,),
                orders=("order_1", "order_2", "order_3"),
                variants=("fixed_total_rank",),
                overrides=("method.alpha=4",),
            )
            + _grid(
                "fixed_total_rank",
                "revision_fixed_total_rank",
                models=("qwen3_4b_base", "qwen3_8b_base"),
                benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
                methods=tuple(
                    method
                    for method in MAIN_METHODS
                    if method not in TASK_BLOCK_METHODS
                    and method != "mature_sfor"
                ),
                ranks=(8,),
                orders=("order_1", "order_2", "order_3"),
                variants=("fixed_total_rank",),
            )
            + _grid(
                "fixed_total_rank",
                "revision_fixed_total_rank",
                models=("qwen3_4b_base", "qwen3_8b_base"),
                benchmarks=(FAITHFUL_MAIN_BENCHMARK,),
                methods=("mature_sfor",),
                ranks=(8,),
                orders=("order_1", "order_2", "order_3"),
                variants=("fixed_total_rank",),
                overrides=("method.max_rank=8",),
            )
        ),
        "references": _grid(
            "references",
            "revision_reference_table",
            models=("qwen3_4b_base", "qwen3_8b_base"),
            benchmarks=(
                FAITHFUL_MAIN_BENCHMARK,
                "classification_5",
                "trace",
            ),
            methods=("per_task_lora", "mtl_lora"),
        ),
        "full_references": _grid(
            "full_references",
            "revision_full_reference_table",
            models=("qwen3_4b_base",),
            benchmarks=("classification_5", "trace"),
            methods=("per_task_ft", "mtl"),
        ),
        "sculpting_baseline": _grid(
            "sculpting_baseline",
            "revision_sculpting_baseline_table",
            models=("qwen3_4b_base",),
            benchmarks=("classification_5", "trace"),
            methods=("seqft", "adaptive_svd_ft"),
        ),
        "mechanism": _grid(
            "mechanism",
            "revision_mechanism_figures",
            models=("qwen3_4b_base",),
            benchmarks=("trace",),
            methods=("olora", "sfor", "mature_sfor"),
            variants=("mechanism_probe",),
        ),
        "ablation": _grid(
            "ablation",
            "revision_ablation_table",
            models=("qwen3_4b_base", "qwen3_8b_base"),
            benchmarks=("trace",),
            methods=("sfor", "mature_sfor"),
            variants=(
                "train_ab_freeze_none",
                "freeze_b_no_projection",
                "freeze_b_gradient_projection",
                "freeze_b_wrp",
                "full_sfor",
                "mature_no_expansion",
                "mature_full",
            ),
        ),
        "stability_plasticity": (),
        "scaling": _paired_rank_grid(
            "scaling",
            "revision_scaling_figure",
            model_ranks=QWEN3_DENSE_RELATIVE_RANKS,
            benchmarks=("trace",),
            methods=("olora", "projected_lora", "sfor", "mature_sfor"),
        ),
        "long_horizon": _grid(
            "long_horizon",
            "revision_long_horizon_figure",
            models=("qwen3_4b_base",),
            benchmarks=("classification_15",),
            methods=(
                "seq_lora",
                "olora",
                "projected_lora",
                "sfor",
                "mature_sfor",
            ),
        ),
        "capacity": _grid(
            "capacity",
            "revision_capacity_figure",
            models=("qwen3_4b_base",),
            benchmarks=("trace",),
            methods=("olora", "projected_lora", "sfor", "mature_sfor"),
            ranks=(2, 4, 8, 16, 32),
        ),
    }


def expand_revision_recipe(name: str) -> tuple[ExperimentCell, ...]:
    normalized = name.removeprefix("revision/")
    recipes = _recipes()
    if normalized == "all":
        return tuple(cell for cells in recipes.values() for cell in cells)
    try:
        cells = recipes[normalized]
    except KeyError as exc:
        raise KeyError(
            f"unknown revision recipe {name!r}; choose from {sorted(recipes)}"
        ) from exc
    if normalized == "main":
        audit_faithful_main_grid(cells)
    return cells


def audit_faithful_main_grid(
    cells: tuple[ExperimentCell, ...],
) -> dict[str, object]:
    expected_count = (
        len(MAIN_METHODS)
        * len(FAITHFUL_MAIN_MODELS)
        * len(FAITHFUL_MAIN_ORDERS)
        * len(PAPER_SEEDS)
    )
    if len(cells) != expected_count:
        raise ValueError(
            f"faithful main grid requires {expected_count} cells, got {len(cells)}"
        )
    axes = {
        "methods": tuple(dict.fromkeys(cell.method for cell in cells)),
        "models": tuple(dict.fromkeys(cell.model for cell in cells)),
        "orders": tuple(dict.fromkeys(cell.order for cell in cells)),
        "seeds": tuple(dict.fromkeys(cell.seed for cell in cells)),
    }
    expected_axes = {
        "methods": MAIN_METHODS,
        "models": FAITHFUL_MAIN_MODELS,
        "orders": FAITHFUL_MAIN_ORDERS,
        "seeds": PAPER_SEEDS,
    }
    if axes != expected_axes:
        raise ValueError(f"faithful main grid axes differ: {axes!r}")
    if {cell.benchmark for cell in cells} != {FAITHFUL_MAIN_BENCHMARK}:
        raise ValueError("faithful main grid must use official_cl_benchmark_v3")
    if {cell.variant for cell in cells} != {"main_outcomes"}:
        raise ValueError("faithful main grid must use main_outcomes")
    if any(cell.recipe != "main" or cell.namespace != "revision" for cell in cells):
        raise ValueError("faithful main grid has an invalid recipe or namespace")
    cell_ids = {cell.cell_id for cell in cells}
    if len(cell_ids) != len(cells):
        raise ValueError("faithful main grid contains duplicate cell IDs")
    counts = {
        method: sum(cell.method == method for cell in cells) for method in MAIN_METHODS
    }
    if set(counts.values()) != {18}:
        raise ValueError(f"faithful main grid method counts differ: {counts!r}")
    return {
        "cell_count": len(cells),
        "cells_per_method": 18,
        "benchmark": FAITHFUL_MAIN_BENCHMARK,
        **axes,
    }

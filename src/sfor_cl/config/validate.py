import math

from sfor_cl.config.schema import RootConfig
from sfor_cl.data.official import (
    OFFICIAL_BENCHMARK_V2,
    OFFICIAL_BENCHMARK_V3,
    OFFICIAL_BENCHMARKS,
    OFFICIAL_PROMPT_OLORA_LITERAL,
    OFFICIAL_PROMPT_QWEN_ENHANCED,
)

REGISTERED_METRICS = frozenset(
    {
        "numeric_exact_match",
        "option_accuracy",
        "rouge_l",
        "class_accuracy",
        "official_exact_match",
    }
)
REGISTERED_METHODS = frozenset(
    {
        "seqft",
        "seq_lora",
        "inc_lora",
        "replay",
        "replay_5pct",
        "lwf",
        "n_lora",
        "per_task_ft",
        "mtl",
        "per_task_lora",
        "mtl_lora",
        "ewc",
        "base_svd",
        "projected_lora",
        "projected_lora_wrp",
        "projected_lora_freeze_b",
        "adaptive_svd_ft",
        "olora",
        "sfor",
        "mature_sfor",
        "sd_lora",
        "inflora",
        "cl_lora",
        "gorp",
        "olora_bsr",
        "olora_bsr_no_wrp",
        "olora_wrp_only",
        "sd_lora_bsr",
        "bod_projected_lora",
        "bod_olora",
        "olora_hard_only",
        "olora_retraction_only",
        "olora_retraction_projection",
        "olora_effective_only",
        "olora_bsr_clean",
        "olora_wrp_diagnostic",
    }
)


class ConfigError(ValueError):
    """Raised before loading assets when a run configuration is invalid."""


def validate_config(config: RootConfig) -> None:
    errors: list[str] = []
    method = config.method
    if method.name not in REGISTERED_METHODS:
        errors.append(f"unknown method: {method.name}")
    if method.rank <= 0:
        errors.append("rank must be positive")
    if method.name == "mature_sfor" and method.max_rank is None:
        errors.append("mature_sfor requires max_rank")
    if method.max_rank is not None and method.max_rank < method.rank:
        errors.append("max_rank cannot be smaller than initial rank")
    if not 0.0 < method.tau <= 1.0:
        errors.append("tau must be in (0, 1]")
    if method.k_min <= 0 or method.max_k < method.k_min:
        errors.append("subspace limits require 0 < k_min <= max_k")
    if method.replay_capacity <= 0:
        errors.append("replay capacity must be positive")
    if not 0.0 < method.replay_fraction <= 1.0:
        errors.append("replay fraction must be in (0, 1]")
    if method.ewc_lambda < 0 or method.fisher_samples <= 0:
        errors.append("EWC requires non-negative lambda and positive Fisher samples")
    if method.lwf_temperature <= 0 or method.lwf_weight < 0:
        errors.append("LwF requires positive temperature and non-negative weight")
    if method.n_lora_l1_weight < 0:
        errors.append("N-LoRA effective-update L1 weight must be non-negative")
    if method.name in {
        "bod_projected_lora",
        "bod_olora",
        "olora_hard_only",
        "olora_effective_only",
        "olora_bsr_clean",
    }:
        if (
            not math.isfinite(method.bsr_effective_weight)
            or method.bsr_effective_weight < 0.0
        ):
            errors.append("BOD-aware BSR weight must be finite and non-negative")
        if method.bsr_wide_max_k <= method.max_k:
            errors.append("BOD-aware BSR wide rank must exceed max_k")
    if not 0.0 < method.sd_gate_initial <= 1.0:
        errors.append("SD-LoRA gate initialization must be in (0, 1]")
    if not (
        0.0
        < method.inflora_lambda_start
        <= method.inflora_lambda_end
        <= 1.0
    ):
        errors.append("InfLoRA thresholds require 0 < start <= end <= 1")
    if method.inflora_feature_samples <= 0:
        errors.append("InfLoRA feature sample budget must be positive")
    if method.name == "cl_lora" and set(method.target_modules) != {"q_proj", "v_proj"}:
        errors.append("CL-LoRA requires Q/V-only target modules")
    if method.cl_lora_temperature <= 0 or method.cl_lora_kd_weight < 0:
        errors.append(
            "CL-LoRA requires positive temperature and non-negative KD weight"
        )
    if method.cl_lora_specific_orthogonality_weight < 0:
        errors.append("CL-LoRA orthogonality weight must be non-negative")
    if method.name == "gorp" and set(method.target_modules) != {"q_proj", "v_proj"}:
        errors.append("GORP requires Q/V-only target modules")
    if not 0.0 < method.gorp_energy <= 1.0:
        errors.append("GORP energy must be in (0, 1]")
    if not (
        0.0
        <= method.svd_minimum_retention_ratio
        <= method.svd_target_retention_ratio
        <= 1.0
    ):
        errors.append("Adaptive SVD requires 0 <= mrr <= trr <= 1")
    if method.svd_sample_budget <= 0:
        errors.append("Adaptive SVD sample budget must be positive")
    if config.evaluation.batch_size <= 0:
        errors.append("evaluation batch size must be positive")
    if config.evaluation.max_new_tokens <= 0:
        errors.append("evaluation max_new_tokens must be positive")
    if config.evaluation.decoding not in {
        "free_greedy",
        "manifest_option_constrained_greedy",
    }:
        errors.append("unsupported evaluation decoding strategy")
    if config.probe.every_optimizer_steps <= 0:
        errors.append("probe interval must be positive")
    if config.probe.anchor_samples <= 0 or config.probe.logit_anchor_samples <= 0:
        errors.append("probe anchor sample counts must be positive")
    if config.probe.batch_size <= 0:
        errors.append("probe batch size must be positive")
    if config.probe.analysis_seed < 0:
        errors.append("probe analysis seed must be non-negative")
    if any(
        value is not None and value <= 0
        for value in (
            config.experiment.train_sample_cap,
            config.experiment.test_sample_cap,
        )
    ):
        errors.append("experiment sample caps must be positive when set")
    if not 0 <= config.probe.trace_task_index < len(config.benchmark.tasks):
        errors.append("probe trace task index must select a benchmark task")
    if config.probe.fisher_quadratic:
        errors.append(
            "Fisher quadratic runtime probe is not implemented for rank expansion"
        )
    if config.experiment.paper_run and config.trainer.effective_batch_size != 8:
        errors.append("paper effective batch size must equal 8")
    if config.experiment.max_tasks is not None and not (
        1 <= config.experiment.max_tasks <= len(config.benchmark.tasks)
    ):
        errors.append("experiment max_tasks must select existing benchmark tasks")
    if config.trainer.scheduler not in {"linear", "constant"}:
        errors.append("scheduler must be linear or constant")
    if config.trainer.max_input_length <= 0:
        errors.append("max_input_length must be positive")
    if config.trainer.precision not in {"bf16", "fp32"}:
        errors.append("training precision must be bf16 or fp32")
    if config.benchmark.order not in {"canonical", "order_1", "order_2", "order_3"}:
        errors.append("benchmark order must be canonical or order_1..order_3")
    if config.model.quantization not in {"none", "4bit", "8bit"}:
        errors.append("model quantization must be none, 4bit, or 8bit")
    for task in config.benchmark.tasks:
        if task.metric not in REGISTERED_METRICS:
            errors.append(f"unregistered metric {task.metric!r} for {task.name}")
        if task.train_samples <= 0 or task.test_samples <= 0:
            errors.append(f"sample counts must be positive for {task.name}")
    if config.benchmark.name in OFFICIAL_BENCHMARKS:
        variable_rank = config.experiment.variant in {
            "fixed_total_rank",
            "rank_ablation_v1",
        }
        if variable_rank:
            if (config.method.rank, config.method.alpha) not in {
                (2, 4),
                (8, 32),
                (4, 16),
                (16, 64),
                (32, 128),
            }:
                errors.append("rank ablation v3 requires alpha/r=4")
        elif config.method.rank != 8:
            errors.append("official CL protocol requires rank=8")
        if tuple(config.method.target_modules) != ("q_proj", "v_proj"):
            errors.append("official CL protocol requires q_proj/v_proj targets")
        if (not variable_rank and config.method.alpha != 32) or (
            config.method.dropout != 0.1
        ):
            errors.append("official CL protocol requires alpha=32 and dropout=0.1")
        trainer = config.trainer
        if (
            trainer.epochs != 1
            or trainer.micro_batch_size != 1
            or trainer.gradient_accumulation_steps != 8
            or trainer.learning_rate != 1e-4
            or trainer.weight_decay != 0.0
            or trainer.scheduler != "constant"
            or trainer.max_input_length != 512
        ):
            errors.append(
                "official CL protocol requires 1 epoch, micro_batch=1, "
                "accumulation=8, lr=1e-4, wd=0, constant scheduler, max_input=512"
            )
        if config.evaluation.max_new_tokens != 50:
            errors.append("official CL protocol requires max_new_tokens=50")
        required_decoding = (
            "manifest_option_constrained_greedy"
            if config.benchmark.name == OFFICIAL_BENCHMARK_V2
            else "free_greedy"
        )
        if config.evaluation.decoding != required_decoding:
            errors.append(
                f"{config.benchmark.name} requires decoding={required_decoding}"
            )
        faithful = config.benchmark.name == OFFICIAL_BENCHMARK_V3
        required_prompt = (
            OFFICIAL_PROMPT_OLORA_LITERAL
            if faithful
            else OFFICIAL_PROMPT_QWEN_ENHANCED
        )
        if config.benchmark.prompt_template != required_prompt:
            errors.append(
                f"{config.benchmark.name} requires prompt_template={required_prompt}"
            )
        expected_test_samples = 7_600 if faithful else 200
        if any(
            task.test_samples != expected_test_samples
            for task in config.benchmark.tasks
        ):
            errors.append(
                f"{config.benchmark.name} requires "
                f"test_samples={expected_test_samples} per task"
            )
        required_metric = "official_exact_match" if faithful else "class_accuracy"
        if any(task.metric != required_metric for task in config.benchmark.tasks):
            errors.append(
                f"{config.benchmark.name} requires metric={required_metric}"
            )
    if config.seed not in {42, 2026, 38} and config.experiment.paper_run:
        errors.append("paper seed must be one of 42, 2026, 38")
    if errors:
        raise ConfigError("; ".join(errors))

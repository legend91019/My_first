from sfor_cl.config.schema import RootConfig

REGISTERED_METRICS = frozenset(
    {"numeric_exact_match", "option_accuracy", "rouge_l", "class_accuracy"}
)
REGISTERED_METHODS = frozenset(
    {"seqft", "ewc", "base_svd", "olora", "sfor", "mature_sfor", "sd_lora"}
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
    if config.experiment.paper_run and config.trainer.effective_batch_size != 8:
        errors.append("paper effective batch size must equal 8")
    if config.trainer.scheduler not in {"linear", "constant"}:
        errors.append("scheduler must be linear or constant")
    if config.benchmark.order not in {"canonical", "order_1", "order_2", "order_3"}:
        errors.append("benchmark order must be canonical or order_1..order_3")
    if config.model.quantization not in {"none", "4bit", "8bit"}:
        errors.append("model quantization must be none, 4bit, or 8bit")
    for task in config.benchmark.tasks:
        if task.metric not in REGISTERED_METRICS:
            errors.append(f"unregistered metric {task.metric!r} for {task.name}")
        if task.train_samples <= 0 or task.test_samples <= 0:
            errors.append(f"sample counts must be positive for {task.name}")
    if config.seed not in {42, 2026, 38} and config.experiment.paper_run:
        errors.append("paper seed must be one of 42, 2026, 38")
    if errors:
        raise ConfigError("; ".join(errors))

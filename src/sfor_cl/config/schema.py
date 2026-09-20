from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelConfig:
    alias: str = "qwen3_4b_base"
    local_root: str = "model/weights"
    revision: str | None = None
    quantization: str = "none"


@dataclass(frozen=True, slots=True)
class TaskConfig:
    name: str = "ag_news"
    metric: str = "class_accuracy"
    train_samples: int = 2_000
    test_samples: int = 500
    labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    name: str = "classification_5"
    tasks: tuple[TaskConfig, ...] = (
        TaskConfig("ag_news", "class_accuracy"),
        TaskConfig("amazon_polarity", "class_accuracy"),
        TaskConfig("yelp_polarity", "class_accuracy"),
        TaskConfig("dbpedia_14", "class_accuracy"),
        TaskConfig("yahoo_answers_topics", "class_accuracy"),
    )
    split_seed: int = 42
    order: str = "canonical"
    prompt_template: str = "default"


@dataclass(frozen=True, slots=True)
class MethodConfig:
    name: str = "sfor"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    max_rank: int | None = 13
    tau: float = 0.93
    k_min: int = 4
    max_k: int = 20
    expansion_step: int = 1
    wrp: bool = True
    freeze_b: bool = True
    gradient_projection: bool = True
    orthogonality_weight: float = 0.5
    n_lora_l1_weight: float = 1e-5
    ewc_lambda: float = 1000.0
    fisher_samples: int = 100
    replay_capacity: int = 500
    replay_fraction: float = 0.05
    lwf_temperature: float = 2.0
    lwf_weight: float = 1.0
    svd_minimum_retention_ratio: float = 0.1
    svd_target_retention_ratio: float = 0.8
    svd_sample_budget: int = 128
    sd_gate_initial: float = 0.8
    inflora_lambda_start: float = 0.95
    inflora_lambda_end: float = 0.97
    inflora_feature_samples: int = 256
    cl_lora_temperature: float = 2.0
    cl_lora_kd_weight: float = 5.0
    cl_lora_specific_orthogonality_weight: float = 1e-4
    gorp_energy: float = 0.95
    bsr_effective_weight: float = 1.0
    bsr_wide_max_k: int = 64
    svd_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    epochs: int = 1
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.0
    precision: str = "bf16"
    scheduler: str = "linear"
    max_input_length: int = 1024

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    max_new_tokens: int = 128
    batch_size: int = 8
    save_predictions: bool = True
    decoding: str = "free_greedy"


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    enabled: bool = True
    every_optimizer_steps: int = 50
    anchor_samples: int = 256
    logit_anchor_samples: int = 64
    gauge_normalization: bool = False
    factor_and_update_norms: bool = True
    output_perturbation: bool = True
    logits_kl: bool = True
    representation_drift: bool = True
    projection_energy: bool = True
    fisher_quadratic: bool = False
    analysis_seed: int = 1729
    batch_size: int = 2
    trace_task_index: int = 1


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str = "smoke"
    variant: str = "default"
    cell_id: str = ""
    paper_run: bool = True
    output_root: str = "runs"
    selection_mode: str = ""
    selection_candidate_id: str = ""
    selection_config_hash: str = ""
    validation_split_hash: str = ""
    selection_lock_hash: str = ""
    protocol_hash: str = ""
    asset_manifest_hash: str = ""
    deployment_commit: str = ""
    deployment_tree: str = ""
    deployment_archive_sha256: str = ""
    max_tasks: int | None = None
    stage_evaluation: bool = True
    train_sample_cap: int | None = None
    test_sample_cap: int | None = None


@dataclass(frozen=True, slots=True)
class RootConfig:
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    method: MethodConfig = field(default_factory=MethodConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    extras: dict[str, Any] = field(default_factory=dict, compare=False)

import json
from dataclasses import asdict, replace
from typing import Any

from sfor_cl.config.schema import (
    BenchmarkConfig,
    ExperimentConfig,
    ModelConfig,
    RootConfig,
    TaskConfig,
)
from sfor_cl.config.validate import ConfigError, validate_config
from sfor_cl.data.official import (
    OFFICIAL_BENCHMARK,
    OFFICIAL_BENCHMARK_V1,
    OFFICIAL_BENCHMARK_V2,
    OFFICIAL_BENCHMARK_V3,
    OFFICIAL_BENCHMARKS,
    OFFICIAL_DATA_ROOT,
    OFFICIAL_PROMPT_OLORA_LITERAL,
    OFFICIAL_PROMPT_QWEN_ENHANCED,
    OFFICIAL_TASK_SPECS,
)

MODEL_ALIASES = frozenset(
    {
        "qwen3_0_6b_base",
        "qwen3_1_7b_base",
        "qwen3_4b_base",
        "qwen3_8b_base",
        "qwen3_14b_base",
        "qwen3_32b_base",
        "llama2_7b_hf",
        "qwen2_5_1_5b",
        "qwen2_5_3b_instruct",
        "qwen2_5_32b",
    }
)
QUANTIZED_MODEL_ALIASES = frozenset(
    {
        "qwen3_32b_base",
        "llama2_7b_hf",
        "qwen2_5_1_5b",
        "qwen2_5_3b_instruct",
        "qwen2_5_32b",
    }
)

_CLASSIFICATION_LABEL_COUNTS = {
    "ag_news": 4,
    "amazon_polarity": 2,
    "yelp_polarity": 2,
    "dbpedia_14": 14,
    "yahoo_answers_topics": 10,
    "mnli": 3,
    "qqp": 2,
    "rte": 2,
    "sst2": 2,
    "wic": 2,
    "cb": 3,
    "copa": 2,
    "multirc": 2,
    "boolq": 2,
    "imdb": 2,
}


def _classification_task(
    name: str, train_samples: int = 2_000, test_samples: int = 500
) -> TaskConfig:
    return TaskConfig(
        name,
        "class_accuracy",
        train_samples,
        test_samples,
        tuple(str(index) for index in range(_CLASSIFICATION_LABEL_COUNTS[name])),
    )


def _classification_tasks() -> tuple[TaskConfig, ...]:
    return tuple(
        _classification_task(name)
        for name in (
            "ag_news",
            "amazon_polarity",
            "yelp_polarity",
            "dbpedia_14",
            "yahoo_answers_topics",
        )
    )


def _standard_cl_4_tasks() -> tuple[TaskConfig, ...]:
    """Four-task order shared by recent orthogonal-LoRA comparisons."""
    return tuple(
        _classification_task(name)
        for name in (
            "dbpedia_14",
            "amazon_polarity",
            "yahoo_answers_topics",
            "ag_news",
        )
    )


def _official_cl_tasks(
    *, test_samples: int = 200, metric: str = "class_accuracy"
) -> tuple[TaskConfig, ...]:
    """Official O-LoRA asset caps, in Order-1 canonical order."""

    limits = {
        "dbpedia": 10_000,
        "amazon": 5_000,
        "yahoo": 10_000,
        "agnews": 4_000,
    }
    return tuple(
        TaskConfig(
            name,
            metric,
            limits[name],
            test_samples,
            OFFICIAL_TASK_SPECS[name].labels,
        )
        for name in ("dbpedia", "amazon", "yahoo", "agnews")
    )


def _benchmark(name: str) -> BenchmarkConfig:
    if name == "classification_5":
        return BenchmarkConfig(name, _classification_tasks(), 42)
    if name == "standard_cl_4":
        return BenchmarkConfig(name, _standard_cl_4_tasks(), 42)
    if name in OFFICIAL_BENCHMARKS:
        faithful = name == OFFICIAL_BENCHMARK_V3
        return BenchmarkConfig(
            name,
            _official_cl_tasks(
                test_samples=7_600 if faithful else 200,
                metric="official_exact_match" if faithful else "class_accuracy",
            ),
            42,
            prompt_template=(
                OFFICIAL_PROMPT_OLORA_LITERAL
                if faithful
                else OFFICIAL_PROMPT_QWEN_ENHANCED
            ),
        )
    if name == "classification_15":
        extra = tuple(
            _classification_task(task)
            for task in (
                "mnli",
                "qqp",
                "rte",
                "sst2",
                "wic",
                "cb",
                "copa",
                "multirc",
                "boolq",
                "imdb",
            )
        )
        return BenchmarkConfig(name, _classification_tasks() + extra, 42)
    if name == "trace":
        return BenchmarkConfig(
            name,
            (
                TaskConfig("gsm8k", "numeric_exact_match", 2_000, 250),
                TaskConfig("scienceqa", "option_accuracy", 2_000, 250),
                TaskConfig("dialogsum", "rouge_l", 2_000, 250),
                TaskConfig("codealpaca", "rouge_l", 2_000, 250),
                _classification_task("ag_news", test_samples=250),
            ),
            42,
        )
    raise ConfigError(f"unknown benchmark preset {name!r}")


def _parse_scalar(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def compose_paper_config(overrides: list[str]) -> RootConfig:
    config = RootConfig()
    dotted: list[tuple[str, str]] = []
    explicit_method_fields: set[str] = set()
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override must use key=value: {item!r}")
        key, value = item.split("=", 1)
        if key == "model":
            if value not in MODEL_ALIASES:
                raise ConfigError(f"unknown model preset {value!r}")
            quantization = "4bit" if value in QUANTIZED_MODEL_ALIASES else "none"
            config = replace(
                config,
                model=ModelConfig(alias=value, quantization=quantization),
            )
        elif key == "benchmark":
            config = replace(config, benchmark=_benchmark(value))
        elif key == "method":
            config = replace(config, method=replace(config.method, name=value))
        elif key == "seed":
            config = replace(config, seed=int(value))
        elif key == "experiment":
            config = replace(
                config, experiment=ExperimentConfig(name=value.removeprefix("paper/"))
            )
        elif "." in key:
            dotted.append((key, value))
            if key.startswith("method."):
                explicit_method_fields.add(key.split(".", 1)[1])
        else:
            raise ConfigError(f"unknown override {key!r}")
    if config.method.name == "mature_sfor" and (
        config.model.alias.startswith("qwen3_")
        or config.model.alias == "qwen2_5_3b_instruct"
    ):
        config = replace(
            config,
            method=replace(
                config.method, tau=0.95, max_k=32, expansion_step=2, max_rank=13
            ),
        )
    for key, value in dotted:
        section_name, field_name = key.split(".", 1)
        if section_name not in {
            "method",
            "benchmark",
            "trainer",
            "evaluation",
            "probe",
            "experiment",
            "model",
        }:
            raise ConfigError(f"unknown config section {section_name!r}")
        section = getattr(config, section_name)
        if field_name not in {
            item.name for item in __import__("dataclasses").fields(section)
        }:
            raise ConfigError(f"unknown config field {key!r}")
        config = replace(
            config,
            **{section_name: replace(section, **{field_name: _parse_scalar(value)})},
        )
    permutations_by_benchmark = {
        "classification_5": {
            "canonical": (0, 1, 2, 3, 4),
            "order_1": (0, 1, 2, 3, 4),
            "order_2": (1, 2, 3, 4, 0),
            "order_3": (4, 3, 2, 1, 0),
        },
        "standard_cl_4": {
            "canonical": (0, 1, 2, 3),
            "order_1": (0, 1, 2, 3),
            "order_2": (0, 1, 3, 2),
            "order_3": (2, 1, 3, 0),
        },
        OFFICIAL_BENCHMARK: {
            "canonical": (0, 1, 2, 3),
            "order_1": (0, 1, 2, 3),
            "order_2": (0, 1, 3, 2),
            "order_3": (2, 1, 3, 0),
        },
        OFFICIAL_BENCHMARK_V1: {
            "canonical": (0, 1, 2, 3),
            "order_1": (0, 1, 2, 3),
            "order_2": (0, 1, 3, 2),
            "order_3": (2, 1, 3, 0),
        },
        OFFICIAL_BENCHMARK_V2: {
            "canonical": (0, 1, 2, 3),
            "order_1": (0, 1, 2, 3),
            "order_2": (0, 1, 3, 2),
            "order_3": (2, 1, 3, 0),
        },
    }
    benchmark_permutations = permutations_by_benchmark.get(config.benchmark.name)
    if benchmark_permutations is not None:
        permutation = benchmark_permutations[config.benchmark.order]
        config = replace(
            config,
            benchmark=replace(
                config.benchmark,
                tasks=tuple(config.benchmark.tasks[index] for index in permutation),
            ),
        )
    variant = config.experiment.variant
    if variant == "main_outcomes":
        config = replace(config, probe=replace(config.probe, enabled=False))
    elif variant == "v0_base_svd":
        config = replace(config, method=replace(config.method, name="base_svd"))
    elif variant == "v1_frozen_b":
        config = replace(
            config, method=replace(config.method, name="sfor", freeze_b=True, wrp=False)
        )
    elif variant == "v2_wrp_no_scheduler":
        config = replace(
            config,
            method=replace(config.method, name="sfor", freeze_b=True, wrp=True),
            trainer=replace(config.trainer, scheduler="constant"),
        )
    elif variant == "v3_full_sfor":
        config = replace(
            config,
            method=replace(config.method, name="sfor", freeze_b=True, wrp=True),
            trainer=replace(config.trainer, scheduler="linear"),
        )
    elif variant == "train_ab_freeze_none":
        config = replace(
            config,
            method=replace(
                config.method,
                name="sfor",
                freeze_b=False,
                gradient_projection=False,
                wrp=False,
            ),
        )
    elif variant == "freeze_b_no_projection":
        config = replace(
            config,
            method=replace(
                config.method,
                name="sfor",
                freeze_b=True,
                gradient_projection=False,
                wrp=False,
            ),
        )
    elif variant == "freeze_b_gradient_projection":
        config = replace(
            config,
            method=replace(
                config.method,
                name="sfor",
                freeze_b=True,
                gradient_projection=True,
                wrp=False,
            ),
        )
    elif variant == "freeze_b_wrp":
        config = replace(
            config,
            method=replace(
                config.method,
                name="sfor",
                freeze_b=True,
                gradient_projection=False,
                wrp=True,
            ),
        )
    elif variant == "full_sfor":
        config = replace(
            config,
            method=replace(
                config.method,
                name="sfor",
                freeze_b=True,
                gradient_projection=True,
                wrp=True,
            ),
        )
    elif variant == "mature_no_expansion":
        config = replace(
            config,
            method=replace(config.method, name="mature_sfor", expansion_step=0),
        )
    elif variant == "mature_full":
        config = replace(
            config,
            method=replace(config.method, name="mature_sfor"),
        )
    elif variant == "gauge_normalized":
        config = replace(config, probe=replace(config.probe, gauge_normalization=True))
    elif variant == "fisher_probe":
        config = replace(config, probe=replace(config.probe, fisher_quadratic=True))
    elif variant == "mechanism_probe":
        config = replace(
            config,
            probe=replace(
                config.probe,
                every_optimizer_steps=10,
                anchor_samples=256,
                logit_anchor_samples=64,
            ),
        )
    elif variant.startswith("k_"):
        budget = int(variant.split("_", 1)[1])
        config = replace(
            config, method=replace(config.method, k_min=budget, max_k=budget)
        )
    if config.method.name == "olora_wrp_only":
        config = replace(
            config, method=replace(config.method, orthogonality_weight=0.0)
        )
    if (
        config.method.max_rank is not None
        and config.method.rank > config.method.max_rank
    ):
        config = replace(
            config, method=replace(config.method, max_rank=config.method.rank + 5)
        )
    if config.benchmark.name in OFFICIAL_BENCHMARKS:
        constrained = config.benchmark.name == OFFICIAL_BENCHMARK_V2
        variable_rank = config.experiment.variant in {
            "fixed_total_rank",
            "rank_ablation_v1",
        }
        config = replace(
            config,
            method=replace(
                config.method,
                rank=(
                    config.method.rank
                    if variable_rank and "rank" in explicit_method_fields
                    else 8
                ),
                alpha=(
                    config.method.alpha
                    if variable_rank and "alpha" in explicit_method_fields
                    else 32
                ),
                dropout=0.1,
                target_modules=("q_proj", "v_proj"),
            ),
            trainer=replace(
                config.trainer,
                epochs=1,
                micro_batch_size=1,
                gradient_accumulation_steps=8,
                learning_rate=1e-4,
                weight_decay=0.0,
                scheduler="constant",
                max_input_length=512,
            ),
            evaluation=replace(
                config.evaluation,
                max_new_tokens=50,
                batch_size=4,
                decoding=(
                    "manifest_option_constrained_greedy"
                    if constrained
                    else "free_greedy"
                ),
            ),
        )
        if config.experiment.name == "smoke":
            config = replace(
                config,
                experiment=replace(
                    config.experiment,
                    name={
                        OFFICIAL_BENCHMARK_V1: "faithful_standard_cl_v1",
                        OFFICIAL_BENCHMARK_V2: "faithful_standard_cl_v2",
                        OFFICIAL_BENCHMARK_V3: "faithful_standard_cl_v3",
                    }[config.benchmark.name],
                    output_root={
                        OFFICIAL_BENCHMARK_V1: "runs/faithful_standard_cl_v1",
                        OFFICIAL_BENCHMARK_V2: "runs/faithful_standard_cl_v2",
                        OFFICIAL_BENCHMARK_V3: "runs/faithful_standard_cl_v3",
                    }[config.benchmark.name],
                ),
            )
        config = _attach_official_asset_hash(config)
    validate_config(config)
    return config


def _attach_official_asset_hash(config: RootConfig) -> RootConfig:
    """Include the immutable asset manifest hash in stable run identity."""

    path = OFFICIAL_DATA_ROOT / "manifest.json"
    protocol_hash = config.benchmark.name
    if not path.is_file():
        return replace(
            config,
            experiment=replace(config.experiment, protocol_hash=protocol_hash),
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    asset_hash = str(payload.get("asset_hash", ""))
    return replace(
        config,
        experiment=replace(
            config.experiment,
            protocol_hash=protocol_hash,
            asset_manifest_hash=asset_hash,
        ),
    )


def config_json(config: RootConfig) -> str:
    return json.dumps(asdict(config), indent=2, sort_keys=True)

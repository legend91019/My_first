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

MODEL_ALIASES = frozenset(
    {"llama2_7b_hf", "qwen2_5_1_5b", "qwen2_5_3b_instruct", "qwen2_5_32b"}
)


def _classification_tasks() -> tuple[TaskConfig, ...]:
    return tuple(
        TaskConfig(name, "class_accuracy", 2_000, 500)
        for name in (
            "ag_news",
            "amazon_polarity",
            "yelp_polarity",
            "dbpedia_14",
            "yahoo_answers_topics",
        )
    )


def _benchmark(name: str) -> BenchmarkConfig:
    if name == "classification_5":
        return BenchmarkConfig(name, _classification_tasks(), 42)
    if name == "classification_15":
        extra = tuple(
            TaskConfig(task, "class_accuracy", 2_000, 500)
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
                TaskConfig("ag_news", "class_accuracy", 2_000, 250),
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
            config = replace(config, model=ModelConfig(alias=value))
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
    if (
        config.method.name == "mature_sfor"
        and config.model.alias == "qwen2_5_3b_instruct"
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
    order_permutations = {
        "canonical": (0, 1, 2, 3, 4),
        "order_1": (0, 1, 2, 3, 4),
        "order_2": (1, 2, 3, 4, 0),
        "order_3": (4, 3, 2, 1, 0),
    }
    if len(config.benchmark.tasks) == 5:
        permutation = order_permutations[config.benchmark.order]
        config = replace(
            config,
            benchmark=replace(
                config.benchmark,
                tasks=tuple(config.benchmark.tasks[index] for index in permutation),
            ),
        )
    variant = config.experiment.variant
    if variant == "v0_base_svd":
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
    elif variant.startswith("k_"):
        budget = int(variant.split("_", 1)[1])
        config = replace(
            config, method=replace(config.method, k_min=budget, max_k=budget)
        )
    if (
        config.method.max_rank is not None
        and config.method.rank > config.method.max_rank
    ):
        config = replace(
            config, method=replace(config.method, max_rank=config.method.rank + 5)
        )
    validate_config(config)
    return config


def config_json(config: RootConfig) -> str:
    return json.dumps(asdict(config), indent=2, sort_keys=True)

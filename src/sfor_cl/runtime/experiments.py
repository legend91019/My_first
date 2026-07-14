import itertools
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

PAPER_SEEDS = (42, 2026, 38)
ALL_ARTIFACTS = tuple(
    [f"table_{number:02d}" for number in range(1, 20)]
    + [f"figure_{number:02d}" for number in range(1, 10)]
)


@dataclass(frozen=True, slots=True)
class ExperimentCell:
    recipe: str
    model: str
    benchmark: str
    method: str
    seed: int | None
    epochs: int = 1
    rank: int = 8
    order: str = "canonical"
    variant: str = "default"
    artifacts: tuple[str, ...] = ()

    @property
    def cell_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return f"{self.recipe}-{sha256(payload.encode()).hexdigest()[:12]}"

    def command(self) -> str:
        values: tuple[str, ...] = (
            f"experiment=paper/{self.recipe}",
            f"model={self.model}",
            f"benchmark={self.benchmark}",
            f"method={self.method}",
            f"trainer.epochs={self.epochs}",
            f"method.rank={self.rank}",
            f"benchmark.order={self.order}",
            f"experiment.variant={self.variant}",
        )
        if self.seed is not None:
            values += (f"seed={self.seed}",)
        return "python -m sfor_cl.cli run " + " ".join(values)

    def to_dict(self) -> dict[str, Any]:
        return {"cell_id": self.cell_id, "command": self.command(), **asdict(self)}


def _grid(
    recipe: str,
    artifacts: tuple[str, ...],
    *,
    models: tuple[str, ...],
    benchmarks: tuple[str, ...],
    methods: tuple[str, ...],
    epochs: tuple[int, ...] = (1,),
    ranks: tuple[int, ...] = (8,),
    orders: tuple[str, ...] = ("canonical",),
    variants: tuple[str, ...] = ("default",),
    seeded: bool = True,
) -> tuple[ExperimentCell, ...]:
    seeds: tuple[int | None, ...] = PAPER_SEEDS if seeded else (None,)
    axes = itertools.product(
        models, benchmarks, methods, seeds, epochs, ranks, orders, variants
    )
    return tuple(
        ExperimentCell(
            recipe,
            model,
            benchmark,
            method,
            seed,
            epoch,
            rank,
            order,
            variant,
            artifacts,
        )
        for model, benchmark, method, seed, epoch, rank, order, variant in axes
    )


_MAIN_METHODS = ("seqft", "ewc", "base_svd", "olora", "sfor", "mature_sfor")


def _recipes() -> dict[str, tuple[ExperimentCell, ...]]:
    recipes = {
        "classification_scale_depth": _grid(
            "classification_scale_depth",
            ("table_01", "table_03", "table_04", "table_05", "table_06", "figure_03"),
            models=("llama2_7b_hf", "qwen2_5_3b_instruct"),
            benchmarks=("classification_5",),
            methods=_MAIN_METHODS,
            epochs=(1, 3, 5),
        ),
        "trace_scale_depth": _grid(
            "trace_scale_depth",
            ("table_02", "table_07", "table_08", "table_09"),
            models=("llama2_7b_hf", "qwen2_5_3b_instruct"),
            benchmarks=("trace",),
            methods=_MAIN_METHODS,
            epochs=(1, 3, 5),
        ),
        "classification_orders": _grid(
            "classification_orders",
            ("table_10", "table_11"),
            models=("llama2_7b_hf",),
            benchmarks=("classification_5",),
            methods=_MAIN_METHODS,
            orders=("order_1", "order_2", "order_3", "order_4", "order_5"),
        ),
        "component_ablation": _grid(
            "component_ablation",
            ("table_12",),
            models=("llama2_7b_hf",),
            benchmarks=("trace",),
            methods=("sfor",),
            variants=("gradient_only", "freeze_b", "freeze_b_wrp", "mature_sfor"),
        ),
        "trace_orders": _grid(
            "trace_orders",
            tuple(f"table_{number:02d}" for number in range(13, 20)),
            models=("llama2_7b_hf",),
            benchmarks=("trace",),
            methods=_MAIN_METHODS,
            orders=("order_1", "order_2", "order_3", "order_4", "order_5"),
        ),
        "framework_diagram": _grid(
            "framework_diagram",
            ("figure_01",),
            models=("none",),
            benchmarks=("none",),
            methods=("mature_sfor",),
            seeded=False,
        ),
        "micro_dynamics": _grid(
            "micro_dynamics",
            ("figure_02",),
            models=("qwen2_5_3b_instruct", "llama2_7b_hf"),
            benchmarks=("trace",),
            methods=("olora", "sfor", "mature_sfor"),
        ),
        "long_horizon_15": _grid(
            "long_horizon_15",
            ("figure_04", "figure_05"),
            models=("llama2_7b_hf",),
            benchmarks=("classification_15",),
            methods=("seqft", "olora", "sfor", "mature_sfor"),
        ),
        "orthogonal_budget": _grid(
            "orthogonal_budget",
            ("figure_06",),
            models=("qwen2_5_3b_instruct", "llama2_7b_hf"),
            benchmarks=("trace",),
            methods=("mature_sfor",),
            variants=("k_4", "k_8", "k_12", "adaptive"),
        ),
        "extreme_scale_probes": _grid(
            "extreme_scale_probes",
            ("figure_07", "figure_08"),
            models=("qwen2_5_32b", "qwen2_5_1_5b"),
            benchmarks=("trace",),
            methods=("olora", "sfor"),
        ),
        "lora_rank_ablation": _grid(
            "lora_rank_ablation",
            ("figure_09",),
            models=("llama2_7b_hf",),
            benchmarks=("trace",),
            methods=("olora", "sfor", "mature_sfor"),
            ranks=(4, 8, 16, 32),
        ),
        "sd_lora_comparison": _grid(
            "sd_lora_comparison",
            (),
            models=("qwen2_5_3b_instruct", "llama2_7b_hf"),
            benchmarks=("trace",),
            methods=("sd_lora", "mature_sfor"),
            variants=("setting_1", "setting_2", "setting_3", "setting_4"),
        ),
    }
    return recipes


def expand_recipe(name: str) -> tuple[ExperimentCell, ...]:
    normalized = name.removeprefix("paper/")
    recipes = _recipes()
    if normalized == "all":
        return tuple(cell for cells in recipes.values() for cell in cells)
    try:
        return recipes[normalized]
    except KeyError as exc:
        raise KeyError(
            f"unknown paper recipe {name!r}; choose from {sorted(recipes)}"
        ) from exc

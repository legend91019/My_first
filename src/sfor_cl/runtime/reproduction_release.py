"""Typed contract and lightweight audit for the paper reproduction surface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from sfor_cl.runtime.experiments import PAPER_SEEDS, ExperimentCell
from sfor_cl.runtime.revision_experiments import expand_revision_recipe


@dataclass(frozen=True, slots=True)
class RecipeSlice:
    recipe: str
    models: tuple[str, ...] = ()
    benchmark: str | None = None
    methods: tuple[str, ...] = ()
    orders: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ReleaseManifest:
    schema_version: int
    recipe_slices: tuple[RecipeSlice, ...]
    standalone_entrypoints: tuple[str, ...]
    excluded_recipes: tuple[str, ...]
    repo_root: Path


@dataclass(frozen=True, slots=True)
class RecipeAudit:
    recipe: str
    cell_count: int
    models: tuple[str, ...]
    benchmarks: tuple[str, ...]
    methods: tuple[str, ...]
    orders: tuple[str, ...]
    seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ReleaseAudit:
    schema_version: int
    recipe_slices: tuple[RecipeAudit, ...]
    standalone_entrypoints: tuple[str, ...]
    excluded_recipes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        slices = []
        for item in self.recipe_slices:
            payload = asdict(item)
            for field in ("models", "benchmarks", "methods", "orders", "seeds"):
                payload[field] = list(payload[field])
            slices.append(payload)
        return {
            "schema_version": self.schema_version,
            "recipe_slices": slices,
            "standalone_entrypoints": list(self.standalone_entrypoints),
            "excluded_recipes": list(self.excluded_recipes),
        }


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return tuple(value)


def _seed_tuple(value: object) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError("seeds must be a list of integers")
    return tuple(value)


def _recipe_slice(value: object) -> RecipeSlice:
    if not isinstance(value, dict):
        raise ValueError("each recipe_slices item must be a mapping")
    recipe = value.get("recipe")
    if not isinstance(recipe, str) or not recipe:
        raise ValueError("each recipe slice requires a non-empty recipe")
    benchmark = value.get("benchmark")
    if benchmark is not None and not isinstance(benchmark, str):
        raise ValueError("benchmark must be a string")
    return RecipeSlice(
        recipe=recipe,
        models=_string_tuple(value.get("models"), "models"),
        benchmark=benchmark,
        methods=_string_tuple(value.get("methods"), "methods"),
        orders=_string_tuple(value.get("orders"), "orders"),
        seeds=_seed_tuple(value.get("seeds")),
    )


def load_release_manifest(path: Path) -> ReleaseManifest:
    """Load the release manifest without importing ML runtimes or assets."""
    try:
        payload: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"unable to read release manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("release manifest must be a mapping")
    if payload.get("schema_version") != 1:
        raise ValueError("release manifest schema_version must be 1")
    raw_slices = payload.get("recipe_slices")
    if not isinstance(raw_slices, list) or not raw_slices:
        raise ValueError("recipe_slices must be a non-empty list")
    resolved = path.resolve()
    if len(resolved.parents) < 3:
        raise ValueError("release manifest must live below configs/reproduction")
    return ReleaseManifest(
        schema_version=1,
        recipe_slices=tuple(_recipe_slice(item) for item in raw_slices),
        standalone_entrypoints=_string_tuple(
            payload.get("standalone_entrypoints"), "standalone_entrypoints"
        ),
        excluded_recipes=_string_tuple(
            payload.get("excluded_recipes"), "excluded_recipes"
        ),
        repo_root=resolved.parents[2],
    )


def _select_cells(
    spec: RecipeSlice, cells: tuple[ExperimentCell, ...]
) -> tuple[ExperimentCell, ...]:
    return tuple(
        cell
        for cell in cells
        if (not spec.models or cell.model in spec.models)
        and (spec.benchmark is None or cell.benchmark == spec.benchmark)
        and (not spec.methods or cell.method in spec.methods)
        and (not spec.orders or cell.order in spec.orders)
        and (not spec.seeds or cell.seed in spec.seeds)
    )


def _assert_axis(name: str, declared: tuple[object, ...], actual: set[Any]) -> None:
    if declared and set(declared) != actual:
        raise ValueError(
            f"recipe slice {name!r} does not realize its declared values: "
            f"declared={sorted(declared, key=str)!r}, "
            f"actual={sorted(actual, key=str)!r}"
        )


def _audit_slice(spec: RecipeSlice) -> RecipeAudit:
    try:
        expanded = expand_revision_recipe(spec.recipe)
    except KeyError as exc:
        raise ValueError(f"unknown revision recipe {spec.recipe!r}") from exc
    cells = _select_cells(spec, expanded)
    if not cells:
        raise ValueError(f"recipe slice {spec.recipe!r} selected no cells")
    if len({cell.cell_id for cell in cells}) != len(cells):
        raise ValueError(f"recipe slice {spec.recipe!r} contains duplicate cells")
    cell_seeds = tuple(cell.seed for cell in cells)
    if any(seed is None or seed not in PAPER_SEEDS for seed in cell_seeds):
        raise ValueError(f"recipe slice {spec.recipe!r} contains an unexpected seed")
    if any(seed not in PAPER_SEEDS for seed in spec.seeds):
        raise ValueError(f"recipe slice {spec.recipe!r} declares an unexpected seed")
    _assert_axis(spec.recipe, tuple(spec.models), {cell.model for cell in cells})
    if spec.benchmark is not None:
        _assert_axis(spec.recipe, (spec.benchmark,), {cell.benchmark for cell in cells})
    _assert_axis(spec.recipe, tuple(spec.methods), {cell.method for cell in cells})
    _assert_axis(spec.recipe, tuple(spec.orders), {cell.order for cell in cells})
    realized_seeds = {seed for seed in cell_seeds if seed is not None}
    _assert_axis(spec.recipe, tuple(spec.seeds), realized_seeds)
    if spec.recipe == "second_backbone_order1_v2":
        for cell in cells:
            if "model.quantization=none" not in cell.overrides or any(
                item == "model.quantization=4bit" for item in cell.overrides
            ):
                raise ValueError("second backbone must remain explicitly unquantized")
    return RecipeAudit(
        recipe=spec.recipe,
        cell_count=len(cells),
        models=tuple(sorted({cell.model for cell in cells})),
        benchmarks=tuple(sorted({cell.benchmark for cell in cells})),
        methods=tuple(sorted({cell.method for cell in cells})),
        orders=tuple(sorted({cell.order for cell in cells})),
        seeds=tuple(sorted(realized_seeds)),
    )


def verify_release_manifest(manifest: ReleaseManifest) -> ReleaseAudit:
    """Expand and audit every declared paper-facing experiment slice."""
    names = tuple(item.recipe for item in manifest.recipe_slices)
    if len(set(names)) != len(names):
        raise ValueError("duplicate recipe in public release manifest")
    if "second_backbone_order1_v1" in names:
        raise ValueError("legacy second-backbone v1 cannot be public paper evidence")
    overlap = set(names) & set(manifest.excluded_recipes)
    if overlap:
        raise ValueError(f"public and excluded recipes overlap: {sorted(overlap)!r}")
    if len(set(manifest.standalone_entrypoints)) != len(
        manifest.standalone_entrypoints
    ):
        raise ValueError("duplicate standalone entry point")
    for relative in manifest.standalone_entrypoints:
        path = (manifest.repo_root / relative).resolve()
        try:
            path.relative_to(manifest.repo_root)
        except ValueError as exc:
            raise ValueError(
                f"standalone entry point escapes repository: {relative}"
            ) from exc
        if not path.is_file():
            raise ValueError(f"missing standalone entry point: {relative}")
    audits = tuple(_audit_slice(spec) for spec in manifest.recipe_slices)
    return ReleaseAudit(
        schema_version=manifest.schema_version,
        recipe_slices=audits,
        standalone_entrypoints=manifest.standalone_entrypoints,
        excluded_recipes=manifest.excluded_recipes,
    )

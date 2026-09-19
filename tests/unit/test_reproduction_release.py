from pathlib import Path

import pytest
import yaml

from sfor_cl.runtime.reproduction_release import (
    load_release_manifest,
    verify_release_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_MANIFEST = REPO_ROOT / "configs" / "reproduction" / "paper_release.yaml"


def _write_manifest(tmp_path: Path, payload: dict[str, object]) -> Path:
    root = tmp_path / "repo"
    path = root / "configs" / "reproduction" / "paper_release.yaml"
    path.parent.mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "scripts" / "entry.py").write_text("print('ok')\n", encoding="utf-8")
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _minimal_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "recipe_slices": [
            {
                "recipe": "second_backbone_order1_v2",
                "seeds": [42, 2026, 38],
            }
        ],
        "standalone_entrypoints": ["scripts/entry.py"],
        "excluded_recipes": ["second_backbone_order1_v1"],
    }


def test_canonical_release_manifest_expands_only_current_paper_surface() -> None:
    audit = verify_release_manifest(load_release_manifest(CANONICAL_MANIFEST))
    payload = audit.to_dict()

    by_recipe = {item["recipe"]: item for item in payload["recipe_slices"]}
    assert by_recipe["main"]["cell_count"] == 90
    assert by_recipe["main"]["models"] == ["qwen3_8b_base"]
    assert by_recipe["second_backbone_order1_v2"]["cell_count"] == 15
    assert by_recipe["second_backbone_order1_v2"]["models"] == [
        "mistral_7b_base"
    ]
    assert "second_backbone_order1_v1" not in by_recipe
    assert payload["standalone_entrypoints"] == [
        "scripts/run_mmlu_general_ability_v1.py",
        "scripts/run_mmlu_hard_protection_v1.py",
    ]


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda payload: payload["recipe_slices"].append(
                {"recipe": "second_backbone_order1_v2"}
            ),
            "duplicate recipe",
        ),
        (
            lambda payload: payload["recipe_slices"].append(
                {"recipe": "unknown_recipe"}
            ),
            "unknown revision recipe",
        ),
        (
            lambda payload: payload["recipe_slices"].append(
                {"recipe": "second_backbone_order1_v1"}
            ),
            "legacy second-backbone",
        ),
        (
            lambda payload: payload["recipe_slices"][0].update(
                {"seeds": [42, 2026, 999]}
            ),
            "unexpected seed",
        ),
        (
            lambda payload: payload.update(
                {"standalone_entrypoints": ["scripts/missing.py"]}
            ),
            "missing standalone entry point",
        ),
    ],
)
def test_release_manifest_rejects_invalid_public_contracts(
    tmp_path: Path, mutator, message: str
) -> None:
    payload = _minimal_payload()
    mutator(payload)
    path = _write_manifest(tmp_path, payload)

    with pytest.raises(ValueError, match=message):
        verify_release_manifest(load_release_manifest(path))


def test_release_manifest_rejects_quantized_second_backbone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_manifest(tmp_path, _minimal_payload())
    manifest = load_release_manifest(path)

    from sfor_cl.runtime import reproduction_release as release

    real_expand = release.expand_revision_recipe

    def quantized_expand(name: str):
        cells = real_expand(name)
        if name != "second_backbone_order1_v2":
            return cells
        return tuple(
            type(cell)(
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
                overrides=("model.quantization=4bit",),
            )
            for cell in cells
        )

    monkeypatch.setattr(release, "expand_revision_recipe", quantized_expand)

    with pytest.raises(ValueError, match="unquantized"):
        verify_release_manifest(manifest)

import json
import sys
from dataclasses import asdict, dataclass

from sfor_cl.runtime.experiments import ALL_ARTIFACTS, ExperimentCell, expand_recipe
from sfor_cl.runtime.revision_experiments import expand_revision_recipe


class CoverageError(ValueError):
    """Raised when a report recipe omits a required paper artifact."""


@dataclass(frozen=True, slots=True)
class CoverageReport:
    cell_count: int
    covered_artifacts: tuple[str, ...]
    missing_artifacts: tuple[str, ...]


def verify_coverage(cells: tuple[ExperimentCell, ...]) -> CoverageReport:
    covered = tuple(sorted({item for cell in cells for item in cell.artifacts}))
    missing = tuple(sorted(set(ALL_ARTIFACTS) - set(covered)))
    if missing:
        raise CoverageError("missing paper artifacts: " + ", ".join(missing))
    return CoverageReport(len(cells), covered, missing)


def run_planner(overrides: list[str], dry_run: bool, verify_only: bool) -> int:
    recipe = "all"
    namespace = "paper"
    for override in overrides:
        if override.startswith("experiment="):
            requested = override.split("=", 1)[1]
            if requested.startswith("revision/"):
                namespace = "revision"
                recipe = requested.removeprefix("revision/")
            else:
                recipe = requested.removeprefix("paper/")
    cells = (
        expand_revision_recipe(recipe)
        if namespace == "revision"
        else expand_recipe(recipe)
    )
    try:
        report = (
            verify_coverage(cells)
            if namespace == "paper" and recipe == "all"
            else CoverageReport(
                len(cells),
                tuple(sorted({item for cell in cells for item in cell.artifacts})),
                (),
            )
        )
    except CoverageError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    loaded_ml = sorted(
        name for name in sys.modules if name in {"torch", "transformers", "peft"}
    )
    payload = {
        **asdict(report),
        "loaded_ml_modules": loaded_ml,
    }
    if dry_run and not verify_only:
        payload["cells"] = [cell.to_dict() for cell in cells]
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0

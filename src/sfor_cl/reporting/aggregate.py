import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

PAPER_SEEDS = frozenset({42, 2026, 38})


class AggregationError(ValueError):
    """Raised when report inputs are incomplete or non-finite."""


def aggregate_three_seeds(
    rows: Iterable[dict[str, Any]], group_by: tuple[str, ...], value: str
) -> tuple[dict[str, Any], ...]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_by)].append(row)
    results: list[dict[str, Any]] = []
    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        seeds = {int(row["seed"]) for row in group}
        if seeds != PAPER_SEEDS:
            missing = sorted(PAPER_SEEDS - seeds)
            extra = sorted(seeds - PAPER_SEEDS)
            raise AggregationError(
                f"seed grid mismatch; missing={missing}, extra={extra}"
            )
        values = [float(row[value]) for row in group]
        if len(values) != 3 or not all(math.isfinite(item) for item in values):
            raise AggregationError(f"expected three finite {value} values for {key}")
        result = dict(zip(group_by, key, strict=True))
        result.update(
            {
                f"{value}_mean": statistics.mean(values),
                f"{value}_std": statistics.stdev(values),
                "n": 3,
            }
        )
        results.append(result)
    return tuple(results)

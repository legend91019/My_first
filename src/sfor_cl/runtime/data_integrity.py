import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

from sfor_cl.runtime.manifest import canonical_json


class DataIntegrityError(RuntimeError):
    """Raised when prepared rows differ from their content lock."""


def dataset_content_record(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        digest.update(canonical_json(dict(row)).encode("utf-8"))
        digest.update(b"\n")
        count += 1
    return {"row_count": count, "sha256": digest.hexdigest()}


def verify_dataset_content(
    rows: Iterable[Mapping[str, Any]],
    record: Mapping[str, Any],
    *,
    expected_rows: int,
) -> None:
    locked_count = record.get("row_count")
    if locked_count != expected_rows:
        raise DataIntegrityError(
            "prepared-data lock differs from configured row count: "
            f"expected {expected_rows}, locked {locked_count}"
        )
    actual = dataset_content_record(rows)
    if actual["row_count"] != expected_rows:
        raise DataIntegrityError(
            "prepared split differs from configured row count: "
            f"expected {expected_rows}, found {actual['row_count']}"
        )
    if actual["sha256"] != record.get("sha256"):
        raise DataIntegrityError("prepared split content hash differs from lock")

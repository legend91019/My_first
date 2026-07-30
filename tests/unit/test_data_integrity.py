import importlib

import pytest


def test_dataset_content_lock_detects_row_changes_and_count_mismatches() -> None:
    integrity = importlib.import_module("sfor_cl.runtime.data_integrity")
    rows = [{"text": "alpha", "label": 0}, {"text": "beta", "label": 1}]
    record = integrity.dataset_content_record(rows)

    integrity.verify_dataset_content(rows, record, expected_rows=2)

    with pytest.raises(integrity.DataIntegrityError, match="content hash"):
        integrity.verify_dataset_content(
            [{"text": "changed", "label": 0}, rows[1]],
            record,
            expected_rows=2,
        )
    with pytest.raises(integrity.DataIntegrityError, match="configured row count"):
        integrity.verify_dataset_content(rows, record, expected_rows=3)


def test_dataset_content_hash_is_stable_across_mapping_key_order() -> None:
    integrity = importlib.import_module("sfor_cl.runtime.data_integrity")

    left = integrity.dataset_content_record([{"text": "alpha", "label": 0}])
    right = integrity.dataset_content_record([{"label": 0, "text": "alpha"}])

    assert left == right

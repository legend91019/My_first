"""Verify the immutable official CL_Benchmark asset and print its lock."""

import argparse
import json
from pathlib import Path

from sfor_cl.data.official import OFFICIAL_DATA_ROOT, verify_official_asset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=OFFICIAL_DATA_ROOT)
    args = parser.parse_args()
    manifest = verify_official_asset(args.root)
    summary = {
        "benchmark": manifest["benchmark"],
        "source_commit": manifest["source_commit"],
        "asset_hash": manifest["asset_hash"],
        "tasks": {
            task: {
                "labels": record["labels"],
                "train_rows": record["train"]["row_count"],
                "source_test_rows": record["test"]["source_row_count"],
                "diagnostic_test_cap": record["test"]["row_count"],
                "source_dev_rows": record["dev"]["source_row_count"],
                "diagnostic_dev_cap": record["dev"]["row_count"],
                "train_sha256": record["train"]["sha256"],
                "test_sha256": record["test"]["sha256"],
            }
            for task, record in manifest["tasks"].items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

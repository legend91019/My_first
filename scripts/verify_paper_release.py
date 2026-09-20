#!/usr/bin/env python3
"""Validate and print the source-only paper reproduction contract."""

import argparse
import json
from pathlib import Path

from sfor_cl.runtime.reproduction_release import (
    load_release_manifest,
    verify_release_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/reproduction/paper_release.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = verify_release_manifest(load_release_manifest(args.manifest))
    print(json.dumps(audit.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

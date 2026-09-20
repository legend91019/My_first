"""Run the strict post-run audit for one official benchmark cell."""

import argparse
import json
from pathlib import Path

from sfor_cl.reporting.faithful_cell import audit_faithful_cell


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    result = audit_faithful_cell(args.run_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

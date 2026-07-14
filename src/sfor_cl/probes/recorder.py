from pathlib import Path
from typing import Any


class ProbeRecorder:
    SCHEMA_VERSION = 1

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, **values: Any) -> None:
        row = {"schema_version": self.SCHEMA_VERSION, **values}
        self.rows.append(row)

    def write(self, path: Path) -> None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "pandas and PyArrow are required to write probes"
            ) from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_parquet(path, index=False)

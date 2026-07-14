import csv
from pathlib import Path
from typing import Any


def write_csv_table(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    if not rows:
        raise ValueError("cannot write an empty table")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = tuple(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_latex_table(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    if not rows:
        raise ValueError("cannot write an empty table")
    columns = tuple(rows[0])
    escaped = [column.replace("_", "\\_") for column in columns]
    lines = ["\\begin{tabular}{" + "l" * len(columns) + "}", "\\toprule"]
    lines.append(" & ".join(escaped) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        lines.append(" & ".join(str(row[column]) for column in columns) + " \\\\")
    lines.extend(("\\bottomrule", "\\end{tabular}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

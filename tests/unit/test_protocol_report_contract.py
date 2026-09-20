from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_REPORTS = (
    "reports/protocol/standard_cl_protocol_matrix.md",
    "reports/faithful_standard_cl_gate_en.md",
    "reports/faithful_standard_cl_gate_zh.md",
    "reports/baseline_fidelity/olora.md",
)
pytestmark = pytest.mark.skipif(
    any(not (REPO_ROOT / path).is_file() for path in REQUIRED_REPORTS),
    reason="generated reports are intentionally excluded from the source release",
)


def _report(path: str) -> str:
    return (REPO_ROOT / path).read_text(encoding="utf-8")


def test_v3_release_gate_reports_invalid_outputs_without_requiring_zero() -> None:
    reports = "\n".join(_report(path) for path in REQUIRED_REPORTS)

    assert "zero-illegal release" not in reports.casefold()
    assert "hard-zero release" not in reports.casefold()
    assert "零非法标签\u201d放行门槛" not in reports
    assert "零非法放行标准" not in reports
    assert "非法输出按错误计分" in reports
    assert "不存在标签表、parser、reference 泄漏或系统性生成故障" in reports


def test_olora_verdict_records_passed_behavioral_gate_and_invalid_rate() -> None:
    report = _report("reports/baseline_fidelity/olora.md")

    assert (
        "adapted; behavioral and implementation gate passed, with 0.0421% "
        "free-generation invalid outputs reported"
    ) in report
    assert "32/76,000" in report
    assert "25/30,400" in report

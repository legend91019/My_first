import re
import unittest
from pathlib import Path


class DocumentationSmokeTest(unittest.TestCase):
    PUBLIC_DOCUMENTS = (
        Path("README.md"),
        Path("README_zh-CN.md"),
        Path("model/README.md"),
        Path("data/README.md"),
        Path("plotting/README.md"),
        Path("docs/reproduction.md"),
        Path("docs/methods.md"),
        Path("docs/metrics.md"),
        Path("docs/paper_map.md"),
        Path("docs/historical_audit.md"),
    )

    def test_public_reproduction_documents_exist_and_contain_core_commands(
        self,
    ) -> None:
        required = (
            Path("README.md"),
            Path("docs/reproduction.md"),
            Path("docs/methods.md"),
            Path("docs/historical_audit.md"),
        )

        for path in required:
            with self.subTest(path=path):
                self.assertTrue(path.is_file())
        readme = Path("README.md").read_text(encoding="utf-8")
        self.assertIn("model/download.py", readme)
        self.assertIn("experiment=paper/all", readme)
        self.assertIn("--verify-only", readme)

    def test_release_readmes_and_guardrails_are_publish_ready(self) -> None:
        english = Path("README.md").read_text(encoding="utf-8")
        chinese_path = Path("README_zh-CN.md")
        self.assertTrue(chinese_path.is_file())
        chinese = chinese_path.read_text(encoding="utf-8")

        required_english = (
            "[中文说明](README_zh-CN.md)",
            "Qwen3-8B",
            "Bilinear Optimization Divergence",
            "Semi-Frozen Orthogonal Routing",
            "hard protection",
            "Hugging Face token",
            "Quick start",
            "Full experiment grid",
            "Metric definitions",
            "Expected outputs",
            "Troubleshooting",
            "Do not commit",
            "O-LoRA hard-protection audit",
        )
        required_chinese = (
            "中文说明",
            "Qwen3-8B",
            "双线性优化偏离",
            "半冻结正交路由",
            "hard protection",
            "Hugging Face token",
            "快速开始",
            "完整实验网格",
            "指标定义",
            "预期输出",
            "故障排查",
            "不要提交",
            "O-LoRA hard-protection 审计",
        )
        for token in required_english:
            with self.subTest(readme="english", token=token):
                self.assertIn(token, english)
        for token in required_chinese:
            with self.subTest(readme="chinese", token=token):
                self.assertIn(token, chinese)

        for path in (Path("CONTRIBUTING.md"), Path("SECURITY.md")):
            with self.subTest(path=path):
                self.assertTrue(path.is_file())
                text = path.read_text(encoding="utf-8")
                self.assertIn("anonymous", text.lower())
                self.assertIn("token", text.lower())

        ignore = Path(".gitignore").read_text(encoding="utf-8")
        for pattern in (
            ".pytest-*/",
            ".test-tmp*/",
            ".deploy/",
            "*.tar",
            "*.tar.gz",
            "*.zip",
            ".env",
            "predictions/",
            "checkpoints/",
        ):
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, ignore)

    def test_readmes_match_the_machine_verified_paper_release(self) -> None:
        english = Path("README.md").read_text(encoding="utf-8")
        chinese = Path("README_zh-CN.md").read_text(encoding="utf-8")
        for text in (english, chinese):
            for token in (
                "verify_paper_release.py",
                "official_cl_benchmark_v3",
                "run_mmlu_hard_protection_v1.py",
                "second_backbone_order1_v2",
                "quantization: none",
                "38, 42, 2026",
            ):
                self.assertIn(token, text)
            self.assertNotIn("--recipe second_backbone_order1_v1", text)
            self.assertNotIn("loaded in 4-bit", text)
            self.assertNotIn("以 4-bit 进行", text)
            self.assertNotIn("Completed result bundles should be copied", text)
            self.assertNotIn("完成后的结果 bundle 应", text)
            self.assertNotIn("/diskd/", text)
            self.assertNotIn("/root/" + "autodl-tmp", text)

    def test_runtime_does_not_reference_historical_directories(self) -> None:
        roots = (Path("src"), Path("configs"), Path("scripts"), Path("plotting"))
        forbidden = ("my_first_research", "我的首次研究", "D:\\Desktop")

        for root in roots:
            for path in root.rglob("*"):
                if path.suffix in {".py", ".yaml", ".md"}:
                    text = path.read_text(encoding="utf-8")
                    self.assertFalse(
                        any(token in text for token in forbidden),
                        f"historical input reference in {path}",
                    )

    def test_all_public_explanations_are_bilingual(self) -> None:
        for path in self.PUBLIC_DOCUMENTS:
            with self.subTest(path=path):
                text = path.read_text(encoding="utf-8")
                self.assertIn("## 中文说明", text)
                self.assertIn("## English", text)
                self.assertRegex(text, re.compile(r"[\u4e00-\u9fff]"))

    def test_corrected_main_protocol_and_resource_reporting_are_documented(
        self,
    ) -> None:
        protocol = Path("docs/standard_protocol.md").read_text(encoding="utf-8")
        experiments = Path("docs/revision_experiments.md").read_text(encoding="utf-8")
        lineage = Path("docs/baseline_lineage.md").read_text(encoding="utf-8")
        methods = Path("docs/methods.md").read_text(encoding="utf-8")
        combined = "\n".join((protocol, experiments, lineage, methods))

        for token in (
            "15 methods",
            "36 validation cells",
            "270 cells",
            "old 180-cell",
            "training wall time",
            "evaluation wall time",
            "GPU-hours",
            "peak allocated",
            "auxiliary forwards",
            "causal-LM adaptation",
            "O-LoRA + BSR",
            "SD-LoRA + BSR",
            "mechanism_trace_v1",
            "21-cell",
        ):
            self.assertIn(token, combined)
        self.assertIn("e08b00edd54f2f10cf2f9826eae7d44fdcb6354b", lineage)
        self.assertIn("8bacded6eb44786db071f66fb90a87dd660d94ea", lineage)
        self.assertIn("df4e74efe589ca1aa872d3843315ab6851192cf3", lineage)
        self.assertIn("07117e1fc4a5f5ad9308a815a42cee8f46502dc8", lineage)
        self.assertIn("7301afe5f0e3ef68461fda4b0d103dd83b2b6277", lineage)
        self.assertIn("sum(abs(A_old @ A_new.T))", lineage)
        self.assertIn("L1(scale * B_new @ A_new)", lineage)
        self.assertIn("lambda / 2", lineage)
        self.assertIn("fixed-total-rank sensitivity", experiments)
        self.assertIn("must not be merged", experiments)
        self.assertNotIn("IncLoRA is InfLoRA", combined)

    def test_current_experiment_reproduction_commands_are_documented(self) -> None:
        reproduction = Path("docs/reproduction.md").read_text(encoding="utf-8")
        for token in (
            "sfor_family_trace_v1",
            "olora_component_trace_v1",
            "olora_component_ablation_v1",
            "audit_experiment_bundle.py",
            "plot_mechanism_family.py",
            "training_state.pt",
            "probe_manifest_hash",
        ):
            self.assertIn(token, reproduction)

    def test_olora_hard_protection_runbook_covers_the_offline_handoff(self) -> None:
        runbook = Path("docs/olora_hard_protection_runbook.md")
        self.assertTrue(runbook.is_file())
        text = runbook.read_text(encoding="utf-8")
        for token in (
            "nvidia-smi",
            "--phase bridge",
            "--phase formal",
            "--action evaluate",
            "--manifest-output",
            "SKIP complete",
            "rsync",
            "scp",
            "GB10",
            "17.8-20.1 GPU-hours",
            "CNY 58-66",
            "one cell per 40 GB GPU",
            "probe.enabled=false",
            "audit_experiment_bundle.py",
            "olora_hard_protection_audit.json",
            "mean/std",
        ):
            self.assertIn(token, text)


if __name__ == "__main__":
    unittest.main()

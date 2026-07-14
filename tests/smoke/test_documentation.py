import re
import unittest
from pathlib import Path


class DocumentationSmokeTest(unittest.TestCase):
    PUBLIC_DOCUMENTS = (
        Path("README.md"),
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


if __name__ == "__main__":
    unittest.main()

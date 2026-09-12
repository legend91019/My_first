import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.data.prepare import (
    deterministic_indices,
    deterministic_split,
    select_train_test_indices,
)
from sfor_cl.training.runner import _load_splits


class _Rows:
    def __init__(self, size: int = 20) -> None:
        self.indices = list(range(size))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {"text": str(self.indices[index]), "label": 0}

    def select(self, indices: list[int] | tuple[int, ...]) -> "_Rows":
        selected = _Rows(0)
        selected.indices = [self.indices[index] for index in indices]
        return selected


class DataSelectionTest(unittest.TestCase):
    def test_indices_are_sorted_unique_and_reproducible(self) -> None:
        first = deterministic_indices(100, 12, seed=42)
        second = deterministic_indices(100, 12, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(first, tuple(sorted(set(first))))
        self.assertEqual(len(first), 12)

    def test_excess_sample_request_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds"):
            deterministic_indices(3, 4, seed=42)

    def test_split_is_disjoint_and_complete(self) -> None:
        train, test = deterministic_split(25, test_count=5, seed=42)

        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(train) | set(test), set(range(25)))

    def test_train_only_dataset_selection_is_disjoint_and_bounded(self) -> None:
        train, test = select_train_test_indices(100, 20, 10, seed=42)

        self.assertEqual((len(train), len(test)), (20, 10))
        self.assertFalse(set(train) & set(test))

    def test_validation_only_loading_never_reads_the_test_split(self) -> None:
        config = compose_paper_config(
            [
                "benchmark=standard_cl_4",
                "experiment.variant=validation_only",
            ]
        )
        loaded: list[Path] = []

        def load(path: Path) -> _Rows:
            loaded.append(Path(path))
            return _Rows()

        fake_datasets = SimpleNamespace(load_from_disk=load)
        with patch.dict("sys.modules", {"datasets": fake_datasets}):
            _load_splits(config, object())

        self.assertTrue(loaded)
        self.assertTrue(all(path.name == "train" for path in loaded))


if __name__ == "__main__":
    unittest.main()

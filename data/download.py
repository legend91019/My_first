import argparse
import json
from pathlib import Path

from sfor_cl.data.prepare import deterministic_indices, select_train_test_indices
from sfor_cl.runtime.assets import write_lock


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and deterministically select a dataset"
    )
    parser.add_argument("name")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--test-samples", type=int, default=500)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.yaml").read_text(encoding="utf-8"))
    try:
        spec = manifest["datasets"][args.name]
    except KeyError as exc:
        raise SystemExit(f"unknown dataset {args.name!r}") from exc
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install this project before downloading datasets") from exc
    dataset = load_dataset(spec["repository"], spec.get("subset"))
    train_name = spec.get("train_split", "train")
    test_name = spec.get("test_split")
    if test_name is None:
        train_indices, test_indices = select_train_test_indices(
            len(dataset[train_name]), args.train_samples, args.test_samples, 42
        )
        selected = {
            "train": dataset[train_name].select(train_indices),
            "test": dataset[train_name].select(test_indices),
        }
        fingerprint_names = (train_name,)
    else:
        train_indices = deterministic_indices(
            len(dataset[train_name]), args.train_samples, 42
        )
        test_indices = deterministic_indices(
            len(dataset[test_name]), args.test_samples, 42
        )
        selected = {
            "train": dataset[train_name].select(train_indices),
            "test": dataset[test_name].select(test_indices),
        }
        fingerprint_names = (train_name, test_name)
    destination = args.root / "prepared" / args.name
    for split, rows in selected.items():
        rows.save_to_disk(destination / split)
    lock_path = args.root / "lock.json"
    lock = (
        json.loads(lock_path.read_text(encoding="utf-8"))
        if lock_path.exists()
        else {"schema_version": 1, "assets": {}}
    )
    lock["assets"][args.name] = {
        "repository": spec["repository"],
        "subset": spec.get("subset"),
        "fingerprints": {
            name: dataset[name]._fingerprint for name in fingerprint_names
        },
        "source_splits": {"train": train_name, "test": test_name},
        "row_counts": {"train": len(selected["train"]), "test": len(selected["test"])},
        "selected_indices": {"train": train_indices, "test": test_indices},
        "split_seed": 42,
        "formatter_version": 1,
    }
    write_lock(lock_path, lock)
    print(f"prepared {args.name} under {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

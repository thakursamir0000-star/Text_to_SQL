from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from t2sql.data import Example, read_jsonl, write_jsonl
from t2sql.portfolio import example_id, select_database_stratified


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_fixed(examples: list[Example], count: int, seed: int) -> tuple[list[Example], list[int]]:
    if count > len(examples):
        raise ValueError(f"Requested {count} examples from a split containing {len(examples)}")
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    chosen_indices = sorted(indices[:count])
    return [examples[index] for index in chosen_indices], chosen_indices


def assert_database_isolation(
    train: list[Example], validation: list[Example], test: list[Example]
) -> None:
    train_databases = {row.db_id for row in train}
    validation_databases = {row.db_id for row in validation}
    test_databases = {row.db_id for row in test}
    if train_databases & validation_databases:
        raise ValueError("Train and validation databases overlap")
    if (train_databases | validation_databases) & test_databases:
        raise ValueError("Spider dev/test databases overlap training databases")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the deterministic portfolio-size splits")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=2500)
    parser.add_argument("--validation-count", type=int, default=200)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified-train", action="store_true")
    args = parser.parse_args()

    source_paths = {
        split: args.source / f"{split}.jsonl" for split in ("train", "validation", "test")
    }
    source = {split: read_jsonl(path) for split, path in source_paths.items()}
    train_selector = select_database_stratified if args.stratified_train else select_fixed
    train, train_indices = train_selector(source["train"], args.train_count, args.seed)
    validation, validation_indices = select_fixed(
        source["validation"], args.validation_count, args.seed + 1
    )
    test, test_indices = select_fixed(source["test"], args.test_count, args.seed + 2)
    assert_database_isolation(train, validation, test)

    args.output.mkdir(parents=True, exist_ok=True)
    selected = {"train": train, "validation": validation, "test": test}
    selected_indices = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    for split, examples in selected.items():
        write_jsonl(examples, args.output / f"{split}.jsonl")

    manifest = {
        "purpose": "fixed lightweight portfolio experiment",
        "seed": args.seed,
        "stratified_train": args.stratified_train,
        "counts": {split: len(rows) for split, rows in selected.items()},
        "source_sha256": {
            split: file_sha256(path) for split, path in source_paths.items()
        },
        "selected": {
            split: [
                {
                    "source_index": index,
                    "example_id": example_id(example),
                    "db_id": example.db_id,
                }
                for index, example in zip(selected_indices[split], selected[split])
            ]
            for split in selected
        },
        "database_isolation": {
            "train_validation_disjoint": True,
            "train_validation_vs_test_disjoint": True,
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "selected"}, indent=2))


if __name__ == "__main__":
    main()

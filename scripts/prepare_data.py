from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2sql.data import load_spider_json, split_train_validation, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a fixed database-level Spider split")
    parser.add_argument(
        "--train-json",
        type=Path,
        action="append",
        required=True,
        help="Training JSON; repeat for train_spider.json and train_others.json",
    )
    parser.add_argument("--dev-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    args = parser.parse_args()

    train_source = [
        example
        for training_path in args.train_json
        for example in load_spider_json(training_path)
    ]
    dev = load_spider_json(args.dev_json)
    train, validation, validation_ids = split_train_validation(
        train_source, args.validation_fraction, args.seed
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, args.output / "train.jsonl")
    write_jsonl(validation, args.output / "validation.jsonl")
    write_jsonl(dev, args.output / "test.jsonl")
    manifest = {
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "train_count": len(train),
        "validation_count": len(validation),
        "test_count": len(dev),
        "validation_db_ids": sorted(validation_ids),
        "test_is_spider_dev": True,
    }
    (args.output / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

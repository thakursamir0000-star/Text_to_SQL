"""Draw the fixed Spider dev sample used to choose the v3 repair variant (ROADMAP_V3.md).

300 questions, seed 42, from Spider dev. Dev databases never appear in the adapters' training
data; this script refuses to write the sample if any dev database does appear in a training file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from t2sql.data import load_spider_json, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-json", type=Path, required=True)
    parser.add_argument("--training-jsonl", type=Path, action="append", default=[],
                        help="training files to check for database overlap (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dev = load_spider_json(args.dev_json)
    dev_dbs = {example.db_id for example in dev}
    for training_file in args.training_jsonl:
        seen = {example.db_id for example in read_jsonl(training_file)}
        overlap = sorted(dev_dbs & seen)
        if overlap:
            raise SystemExit(f"Dev databases appear in {training_file}: {overlap}")

    indices = sorted(random.Random(args.seed).sample(range(len(dev)), args.count))
    sample = [dev[i] for i in indices]
    write_jsonl(sample, args.output)
    manifest = {
        "source": str(args.dev_json),
        "seed": args.seed,
        "count": len(sample),
        "dev_indices": indices,
        "databases": sorted({example.db_id for example in sample}),
        "training_files_checked_for_overlap": [str(p) for p in args.training_jsonl],
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "dev_indices"}, indent=2))


if __name__ == "__main__":
    main()

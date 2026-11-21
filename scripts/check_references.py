from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from t2sql.data import read_jsonl
from t2sql.evaluate import score_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify that every reference SQL scores itself")
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    args = parser.parse_args()

    failures: list[dict] = []
    examples = read_jsonl(args.examples)
    for index, example in enumerate(tqdm(examples)):
        database = args.databases / example.db_id / f"{example.db_id}.sqlite"
        result = score_prediction(database, example.query, example.query, args.timeout_seconds)
        if not result["correct"]:
            failures.append(
                {
                    "index": index,
                    "db_id": example.db_id,
                    "query": example.query,
                    "error": result["reference"]["error"],
                }
            )
    report = {
        "count": len(examples),
        "correct": len(examples) - len(failures),
        "failures": failures,
    }
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit("Reference self-check failed")


if __name__ == "__main__":
    main()

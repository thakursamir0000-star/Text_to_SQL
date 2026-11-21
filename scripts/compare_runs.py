from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2sql.evaluate import mcnemar_exact


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired McNemar comparison of two scored runs")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    a, b = read(args.a), read(args.b)
    if [(x["db_id"], x["question"]) for x in a] != [(x["db_id"], x["question"]) for x in b]:
        raise SystemExit("Runs do not contain the same examples in the same order")
    print(json.dumps(mcnemar_exact([x["correct"] for x in a], [x["correct"] for x in b]), indent=2))


if __name__ == "__main__":
    main()

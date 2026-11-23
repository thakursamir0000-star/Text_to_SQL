from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2sql.data import Example, write_jsonl
from t2sql.repro import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a locked JSONL file from Spider test questions and gold SQL"
    )
    parser.add_argument("--test-json", type=Path, required=True)
    parser.add_argument("--gold-sql", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    questions = json.loads(args.test_json.read_text(encoding="utf-8"))
    gold_rows = [line.rstrip("\n").split("\t") for line in args.gold_sql.open(encoding="utf-8")]
    if len(questions) != len(gold_rows):
        raise SystemExit(
            f"Question/gold count mismatch: {len(questions)} questions vs {len(gold_rows)} gold rows"
        )
    examples: list[Example] = []
    for index, (question, gold) in enumerate(zip(questions, gold_rows)):
        if len(gold) != 2:
            raise SystemExit(f"Malformed gold line {index + 1}; expected SQL<TAB>db_id")
        query, db_id = gold
        if question["db_id"] != db_id:
            raise SystemExit(f"Database mismatch at row {index + 1}")
        examples.append(Example(question["question"], query, db_id))
    write_jsonl(examples, args.output)
    manifest = {
        "locked": True,
        "count": len(examples),
        "test_json_sha256": file_sha256(args.test_json),
        "gold_sql_sha256": file_sha256(args.gold_sql),
        "output_sha256": file_sha256(args.output),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

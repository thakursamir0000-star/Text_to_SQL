from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Select representative v2 failures")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-type", type=int, default=1)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("failure_type"):
            grouped[record["failure_type"]].append(record)
    lines = ["# Representative error analysis", ""]
    for failure_type in sorted(grouped):
        for record in grouped[failure_type][: args.per_type]:
            lines.extend(
                [
                    f"## {failure_type}",
                    "",
                    f"- Database: `{record['db_id']}`",
                    f"- Question: {record['question']}",
                    f"- Predicted: `{record['predicted_sql'] or '<empty>'}`",
                    f"- Reference: `{record['reference_sql']}`",
                    f"- Error: {record.get('error') or 'result mismatch'}",
                    "- Explanation: _fill in after inspecting the schema and result difference_",
                    "",
                ]
            )
    args.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

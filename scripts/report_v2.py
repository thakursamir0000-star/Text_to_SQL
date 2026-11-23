from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2sql.evaluate import mcnemar_exact


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def paired_result(left: Path, right: Path) -> dict:
    a, b = read_jsonl(left), read_jsonl(right)
    if [(row["db_id"], row["question"]) for row in a] != [
        (row["db_id"], row["question"]) for row in b
    ]:
        raise ValueError("Paired runs do not contain the same ordered examples")
    return mcnemar_exact([bool(row["correct"]) for row in a], [bool(row["correct"]) for row in b])


def status(value: bool | None) -> str:
    return "pending" if value is None else ("met" if value else "missed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report pre-registered v2 targets from artifacts")
    parser.add_argument("--base-summary", type=Path, required=True)
    parser.add_argument("--run1-summary", type=Path, required=True)
    parser.add_argument("--run2-summary", type=Path, required=True)
    parser.add_argument("--base-raw", type=Path, required=True)
    parser.add_argument("--run1-raw", type=Path, required=True)
    parser.add_argument("--run2-raw", type=Path, required=True)
    parser.add_argument("--q4-summary", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base, run1, run2 = map(
        read_json, (args.base_summary, args.run1_summary, args.run2_summary)
    )
    base_vs_run2 = paired_result(args.base_raw, args.run2_raw)
    run1_vs_run2 = paired_result(args.run1_raw, args.run2_raw)
    base_accuracy = float(base["execution_accuracy"])
    run1_accuracy = float(run1["execution_accuracy"])
    run2_accuracy = float(run2["execution_accuracy"])
    q4 = read_json(args.q4_summary) if args.q4_summary else None
    benchmark = read_json(args.benchmark) if args.benchmark else None

    checks: dict[str, dict[str, object]] = {
        "V1": {
            "status": status(
                run2_accuracy - base_accuracy >= 0.10
                and float(base_vs_run2["p_value"]) < 0.05
            ),
            "delta": run2_accuracy - base_accuracy,
            "mcnemar_p": base_vs_run2["p_value"],
        },
        "V2": {
            "status": status(run2_accuracy > run1_accuracy),
            "delta": run2_accuracy - run1_accuracy,
            "mcnemar_p": run1_vs_run2["p_value"],
        },
        "V3": {
            "status": status(float(run2["valid_sql_rate"]) >= float(base["valid_sql_rate"])),
            "base_valid_sql_rate": base["valid_sql_rate"],
            "run2_valid_sql_rate": run2["valid_sql_rate"],
        },
        "V4": {
            "status": status(
                None
                if q4 is None
                else run2_accuracy - float(q4["execution_accuracy"]) <= 0.03
            ),
            "accuracy_loss": (
                None if q4 is None else run2_accuracy - float(q4["execution_accuracy"])
            ),
        },
        "V5": {
            "status": status(
                None
                if benchmark is None
                else float(benchmark["median_latency_seconds"]) < 5.0
            ),
            "median_latency_seconds": (
                None if benchmark is None else benchmark["median_latency_seconds"]
            ),
        },
    }
    report = {
        "accuracies": {"base": base_accuracy, "run1": run1_accuracy, "run2": run2_accuracy},
        "targets": checks,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

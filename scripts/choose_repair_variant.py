"""Choose the v3 repair variant from the dev-sample summaries, by the rule fixed in ROADMAP_V3.md.

Among variants A, B and C: the highest dev execution accuracy whose median latency is at most
5 seconds; on a tie, the simpler variant (A, then B, then C). The reference run ("none") is
reported but never chosen. No test data is involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SIMPLICITY = {"A": 0, "B": 1, "C": 2}
MAX_MEDIAN_LATENCY_SECONDS = 5.0


def choose(summaries: dict[str, dict]) -> str:
    eligible = {
        variant: summary
        for variant, summary in summaries.items()
        if variant in SIMPLICITY and summary["median_latency_seconds"] <= MAX_MEDIAN_LATENCY_SECONDS
    }
    if not eligible:
        raise SystemExit("No variant meets the median-latency limit")
    best = max(summary["execution_accuracy"] for summary in eligible.values())
    tied = [v for v, summary in eligible.items() if summary["execution_accuracy"] == best]
    return min(tied, key=SIMPLICITY.__getitem__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--prefix", default="v3-dev-", help="summary files are <prefix><variant>.summary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summaries = {}
    for variant in ("none", *SIMPLICITY):
        path = args.directory / f"{args.prefix}{variant}.summary.json"
        if not path.exists():
            raise SystemExit(f"Missing dev summary: {path}")
        summaries[variant] = json.loads(path.read_text(encoding="utf-8"))
    chosen = choose(summaries)
    table = {
        variant: {
            "execution_accuracy": summary["execution_accuracy"],
            "valid_sql_rate": summary["valid_sql_rate"],
            "median_latency_seconds": summary["median_latency_seconds"],
            "repair": summary.get("repair"),
        }
        for variant, summary in summaries.items()
    }
    report = {"chosen": chosen, "rule": __doc__.strip().splitlines()[2:4], "dev": table}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"chosen": chosen, "dev": {v: round(t["execution_accuracy"], 4) for v, t in table.items()}}))


if __name__ == "__main__":
    main()

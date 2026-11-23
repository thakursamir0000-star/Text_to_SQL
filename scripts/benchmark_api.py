from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from t2sql.data import read_jsonl
from t2sql.models import OpenAICompatibleModel
from t2sql.prompts import build_messages
from t2sql.schema import schema_from_database, trim_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible local server")
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--max-schema-chars", type=int, default=2400)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = OpenAICompatibleModel(args.model, args.base_url, timeout=600)
    records = []
    for index, example in enumerate(read_jsonl(args.examples)[: args.count]):
        database = args.databases / example.db_id / f"{example.db_id}.sqlite"
        schema = trim_schema(schema_from_database(database, 3), args.max_schema_chars)
        result = model.generate_messages(build_messages(schema, example.question), 256)
        tokens_per_second = (
            result.completion_tokens / result.latency_seconds
            if result.completion_tokens is not None and result.latency_seconds > 0
            else None
        )
        records.append(
            {
                "index": index,
                "latency_seconds": result.latency_seconds,
                "completion_tokens": result.completion_tokens,
                "tokens_per_second": tokens_per_second,
            }
        )
    latencies = [row["latency_seconds"] for row in records]
    speeds = [row["tokens_per_second"] for row in records if row["tokens_per_second"]]
    summary = {
        "count": len(records),
        "median_latency_seconds": statistics.median(latencies),
        "mean_latency_seconds": statistics.mean(latencies),
        "mean_tokens_per_second": statistics.mean(speeds) if speeds else None,
        "V5_under_5_seconds": statistics.median(latencies) < 5,
        "records": records,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()

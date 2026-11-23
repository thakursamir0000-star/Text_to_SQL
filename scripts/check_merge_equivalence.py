from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from t2sql.data import read_jsonl
from t2sql.extract import extract_sql
from t2sql.models import HuggingFaceModel
from t2sql.prompts import build_messages
from t2sql.schema import schema_from_database, trim_schema


def predictions(model, examples, databases: Path, max_schema_chars: int) -> list[str]:
    output: list[str] = []
    for example in examples:
        database = databases / example.db_id / f"{example.db_id}.sqlite"
        schema = trim_schema(schema_from_database(database, 3), max_schema_chars)
        generation = model.generate_messages(build_messages(schema, example.question), 256)
        output.append(extract_sql(generation.text))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify merged-model equivalence on fixed examples")
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--max-schema-chars", type=int, default=2400)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    examples = read_jsonl(args.examples)[: args.count]
    adapter_model = HuggingFaceModel(args.base_model, str(args.adapter))
    adapter_predictions = predictions(
        adapter_model, examples, args.databases, args.max_schema_chars
    )
    del adapter_model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    merged_model = HuggingFaceModel(str(args.merged))
    merged_predictions = predictions(
        merged_model, examples, args.databases, args.max_schema_chars
    )
    records = [
        {
            "index": index,
            "db_id": example.db_id,
            "question": example.question,
            "adapter_sql": adapter_sql,
            "merged_sql": merged_sql,
            "identical": adapter_sql == merged_sql,
        }
        for index, (example, adapter_sql, merged_sql) in enumerate(
            zip(examples, adapter_predictions, merged_predictions)
        )
    ]
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    mismatches = sum(not row["identical"] for row in records)
    print(json.dumps({"count": len(records), "mismatches": mismatches}, indent=2))
    if mismatches:
        raise SystemExit("Merged model predictions differ from base + adapter")


if __name__ == "__main__":
    main()

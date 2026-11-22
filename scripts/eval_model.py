from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tqdm import tqdm

from t2sql.data import read_jsonl
from t2sql.evaluate import score_prediction, summarize
from t2sql.extract import extract_sql
from t2sql.models import HuggingFaceModel, OpenAICompatibleModel
from t2sql.prompts import make_prompt
from t2sql.schema import schema_from_database, trim_schema


def build_model(args: argparse.Namespace):
    if args.backend == "hf":
        return HuggingFaceModel(args.model, args.adapter)
    return OpenAICompatibleModel(
        model=args.model,
        base_url=args.base_url,
        api_key=os.environ.get(args.api_key_env, "local"),
        provider=args.provider,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a model once on a fixed JSONL split")
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["hf", "api"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--provider")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--max-schema-chars", type=int, default=12000)
    parser.add_argument("--sample-rows", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from OUTPUT.partial without repeating completed examples",
    )
    args = parser.parse_args()

    partial_output = args.output.with_suffix(args.output.suffix + ".partial")
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite scored run: {args.output}")
    if partial_output.exists() and not args.resume:
        raise SystemExit(f"Partial run exists; pass --resume or remove it: {partial_output}")
    is_openrouter = "openrouter.ai" in args.base_url
    budget = float(os.environ.get("OPENROUTER_BUDGET_USD", "0")) if is_openrouter else None
    api_key = os.environ.get(args.api_key_env)
    if is_openrouter and (not args.provider or not budget or budget <= 0 or not api_key):
        raise SystemExit(
            "OpenRouter runs require an API key, --provider, and positive "
            "OPENROUTER_BUDGET_USD"
        )
    examples = read_jsonl(args.examples)
    records: list[dict] = []
    if partial_output.exists():
        with partial_output.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        for index, record in enumerate(records):
            expected = examples[index]
            if (record["db_id"], record["question"]) != (expected.db_id, expected.question):
                raise SystemExit("Partial output does not match the requested evaluation split")
    model = build_model(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with partial_output.open("a", encoding="utf-8") as partial_handle:
        for index in tqdm(range(len(records), len(examples)), initial=len(records), total=len(examples)):
            example = examples[index]
            spent = sum(row["cost_usd"] or 0 for row in records)
            if budget is not None and spent >= budget:
                raise SystemExit(
                    f"Budget cap reached (${spent:.6f}); partial raw run was preserved"
                )
            database = args.databases / example.db_id / f"{example.db_id}.sqlite"
            schema = trim_schema(
                schema_from_database(database, args.sample_rows), args.max_schema_chars
            )
            prompt = make_prompt(schema, example.question)
            generation = model.generate(prompt, args.max_new_tokens)
            predicted_sql = extract_sql(generation.text)
            score = score_prediction(
                database, predicted_sql, example.query, args.timeout_seconds
            )
            record = {
                "index": index,
                "db_id": example.db_id,
                "question": example.question,
                "reference_sql": example.query,
                "predicted_sql": predicted_sql,
                "difficulty": example.difficulty,
                "correct": score["correct"],
                "exact_match": score["exact_match"],
                "valid_sql": score["valid_sql"],
                "latency_seconds": generation.latency_seconds,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "cost_usd": generation.cost_usd,
                "error": score["predicted"]["error"],
            }
            records.append(record)
            partial_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial_handle.flush()

    partial_output.replace(args.output)
    summary = summarize(records)
    summary.update(
        {
            "model": args.model,
            "backend": args.backend,
            "total_cost_usd": sum(row["cost_usd"] or 0 for row in records),
            "mean_latency_seconds": sum(row["latency_seconds"] for row in records) / len(records),
        }
    )
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

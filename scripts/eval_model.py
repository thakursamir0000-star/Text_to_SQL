from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from tqdm import tqdm

from t2sql.data import read_jsonl
from t2sql.evaluate import score_prediction, summarize
from t2sql.extract import extract_sql
from t2sql.models import Generation, HuggingFaceModel, OpenAICompatibleModel
from t2sql.prompts import build_messages
from t2sql.repair import VARIANTS, generate_with_repair
from t2sql.repro import runtime_metadata
from t2sql.schema import schema_from_database, trim_schema
from t2sql.spider_official import official_exact_match


def build_model(args: argparse.Namespace):
    if args.backend == "hf":
        return HuggingFaceModel(args.model, args.adapter, revision=args.model_revision)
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
    parser.add_argument("--model-revision")
    parser.add_argument("--adapter")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--provider")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--max-schema-chars", type=int, default=12000)
    parser.add_argument("--sample-rows", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--official-tables-json", type=Path)
    parser.add_argument(
        "--official-vendor-directory",
        type=Path,
        default=Path("vendor/spider_test_suite"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from OUTPUT.partial without repeating completed examples",
    )
    parser.add_argument(
        "--repair",
        choices=["none", *VARIANTS],
        default="none",
        help="v3 execution-feedback repair (see ROADMAP_V3.md); 'none' is the original one-attempt run",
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
            repair_fields: dict = {}
            if args.repair == "none":
                messages = build_messages(schema, example.question)
                generation = model.generate_messages(messages, args.max_new_tokens)
                predicted_sql = extract_sql(generation.text)
            else:
                outcome = generate_with_repair(
                    model, database, schema, example.question, args.repair,
                    args.max_new_tokens, args.timeout_seconds,
                )
                predicted_sql = outcome.sql
                generation = Generation(
                    text=outcome.sql,
                    latency_seconds=outcome.latency_seconds,  # every attempt counts
                    prompt_tokens=outcome.prompt_tokens,
                    completion_tokens=outcome.completion_tokens,
                )
                repair_fields = {
                    "repair_variant": args.repair,
                    "needed_repair": outcome.needed_repair,
                    "repaired": outcome.repaired,
                    "model_calls": outcome.model_calls,
                    "attempts": len(outcome.attempts),
                    "first_sql": outcome.first_sql,
                    "first_error": outcome.first_error,
                }
            score = score_prediction(
                database, predicted_sql, example.query, args.timeout_seconds
            )
            official = None
            if args.official_tables_json:
                official = official_exact_match(
                    predicted_sql=predicted_sql,
                    reference_sql=example.query,
                    db_id=example.db_id,
                    database_root=args.databases,
                    tables_json=args.official_tables_json,
                    vendor_directory=args.official_vendor_directory,
                )
            record = {
                "index": index,
                "db_id": example.db_id,
                "question": example.question,
                "reference_sql": example.query,
                "predicted_sql": predicted_sql,
                "difficulty": official["difficulty"] if official else example.difficulty,
                "correct": score["correct"],
                "exact_match": score["exact_match"],
                "valid_sql": score["valid_sql"],
                "failure_type": score["failure_type"],
                "official_exact_match": (
                    official["official_exact_match"] if official else None
                ),
                "latency_seconds": generation.latency_seconds,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "cost_usd": generation.cost_usd,
                "error": score["predicted"]["error"],
                **repair_fields,
            }
            records.append(record)
            partial_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial_handle.flush()

    partial_output.replace(args.output)
    summary = summarize(records)
    official_rows = [row for row in records if row.get("official_exact_match") is not None]
    if official_rows:
        summary["official_exact_match_accuracy"] = sum(
            bool(row["official_exact_match"]) for row in official_rows
        ) / len(official_rows)
    summary.update(
        {
            "model": args.model,
            "backend": args.backend,
            "total_cost_usd": sum(row["cost_usd"] or 0 for row in records),
            "mean_latency_seconds": sum(row["latency_seconds"] for row in records) / len(records),
            "median_latency_seconds": statistics.median(row["latency_seconds"] for row in records),
            "reproducibility": runtime_metadata(
                seed=args.seed,
                model_revision=args.model_revision,
                config={
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                data_files={"examples": args.examples},
            ),
        }
    )
    if args.repair != "none":
        needed = [row for row in records if row["needed_repair"]]
        summary["repair"] = {
            "variant": args.repair,
            "needed_repair": len(needed),
            "needed_repair_share": len(needed) / len(records),
            "repaired": sum(row["repaired"] for row in needed),
            "repaired_share_of_needed": (
                sum(row["repaired"] for row in needed) / len(needed) if needed else None
            ),
            "mean_attempts": sum(row["attempts"] for row in records) / len(records),
            "mean_model_calls": sum(row["model_calls"] for row in records) / len(records),
        }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

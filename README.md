# Text-to-SQL: fine-tune a small model, prove whether it pays off, serve it

This repository turns English questions into SQLite, evaluates the answers by executing them, fine-tunes Qwen2.5-Coder-1.5B-Instruct with QLoRA, exports quantized GGUF models, and serves one through a small Streamlit app.

The experiment is deliberately falsifiable. Its four targets were committed before results:

| Hypothesis | Fixed target |
|---|---|
| H1: fine-tuning helps | at least +15 execution-accuracy points over the untuned 1.5B model |
| H2: it approaches a larger model | within 10 points of `openai/gpt-oss-20b` |
| H3: local serving is useful | $0 API cost and measured usable laptop CPU speed |
| H4: 4-bit survives | Q4_K_M loses no more than 3 points against the merged model |

There are no invented benchmark results in this repository. The `results/` directory contains the fixed hypotheses; summaries appear only after real runs.

## What is implemented

- deterministic Spider loading and a seeded 5% validation split by database;
- the same schema-with-three-rows prompt for every backend;
- Hugging Face and OpenAI-compatible model adapters;
- read-only SQLite execution, a five-second progress timeout, ordered/unordered result comparison, valid-SQL rate, bootstrap confidence intervals, and an exact paired McNemar test;
- immutable raw run outputs and cost/latency/token logging;
- a Colab QLoRA notebook with SQL-completion-only loss and Drive checkpoints;
- Q4_K_M/Q8_0 export commands for llama.cpp;
- a local Streamlit demo for bundled Spider databases or uploaded SQLite files;
- unit tests, linting, and CI that need neither a GPU nor an API key.

The repository can be tested immediately. Benchmark execution still requires the separately approved Spider download, model weights, Colab training, and any paid OpenRouter calls. Those large/external actions are intentionally not automatic.

## Quick start

PowerShell on Windows:

```powershell
python -m venv D:\text-to-sql\.venv
D:\text-to-sql\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,demo]"
Copy-Item .env.example .env
pytest -q
ruff check .
```

Edit `.env` so caches, data, and models live on `D:`. Large paths and secrets are git-ignored.

## Prepare Spider (after approving its download)

Place Spider 1.0 under `D:/text-to-sql/data/spider`, with `train_spider.json`, `dev.json`, and `database/<db_id>/<db_id>.sqlite`. Spider 1.0 is CC BY-SA 4.0; record the exact source URL and archive checksum when downloading it.

```powershell
$env:T2SQL_DATA_DIR = "D:/text-to-sql/data"
python scripts/prepare_data.py `
  --train-json "$env:T2SQL_DATA_DIR/spider/train_spider.json" `
  --dev-json "$env:T2SQL_DATA_DIR/spider/dev.json" `
  --output "$env:T2SQL_DATA_DIR/processed"
```

This writes train/validation/test JSONL plus a split manifest. `test.jsonl` is Spider dev and must not be used for model selection. The manifest makes the validation database set auditable.

Before model evaluation, run a reference-vs-reference sanity pass on all test items with the same scoring path. Unit tests already cover the invariant on a tiny database. For publication-comparable Spider numbers, also run the official Spider test-suite evaluator against the saved predictions and record its version/commit in the result summary; the built-in executor is the fast, dependency-free development harness.

```powershell
python scripts/check_references.py `
  --examples D:/text-to-sql/data/processed/test.jsonl `
  --databases D:/text-to-sql/data/spider/database
```

## Run models

Untuned Hugging Face baseline (GPU recommended):

```powershell
python scripts/eval_model.py `
  --backend hf `
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct `
  --examples D:/text-to-sql/data/processed/test.jsonl `
  --databases D:/text-to-sql/data/spider/database `
  --output results/raw/base.jsonl
```

OpenRouter baseline, only after setting the key, a hard budget, and the exact provider slug:

```powershell
$env:OPENROUTER_API_KEY = "..."
$env:OPENROUTER_BUDGET_USD = "0.20"
python scripts/eval_model.py `
  --backend api `
  --base-url https://openrouter.ai/api/v1 `
  --model openai/gpt-oss-20b `
  --provider YOUR_PINNED_PROVIDER `
  --examples D:/text-to-sql/data/processed/test.jsonl `
  --databases D:/text-to-sql/data/spider/database `
  --output results/raw/gpt-oss-20b.jsonl
```

The runner refuses to overwrite an existing scored run. OpenRouter use is rejected unless both a provider and positive `OPENROUTER_BUDGET_USD` are present. It checks reported spend before each subsequent request; set an account-level provider budget too, because no client can prevent a single request from exceeding a tiny remaining balance.

Compare paired outcomes:

```powershell
python scripts/compare_runs.py results/raw/fine-tuned.jsonl results/raw/base.jsonl
```

## Fine-tune

Open `notebooks/train_colab.ipynb` in a Colab GPU runtime. The notebook pins its training packages, uses the fixed seed/config, masks prompt tokens from the loss, evaluates only on the database-disjoint validation set, early-stops on validation loss, and saves the adapter to Drive. Do not load Spider dev in the notebook.

Evaluate the adapter with `--backend hf --adapter <adapter-path>` and the same remaining arguments as the untuned run.

Merge it before GGUF conversion:

```powershell
python scripts/merge_adapter.py `
  --adapter D:/text-to-sql/models/adapter `
  --output D:/text-to-sql/models/merged
```

## Export and serve locally

After merging the adapter into a Hugging Face model directory, and after separately approving/installing llama.cpp:

```powershell
.\scripts\export_gguf.ps1 `
  -MergedModel D:\text-to-sql\models\merged `
  -LlamaCpp D:\tools\llama.cpp `
  -OutputDirectory D:\text-to-sql\models\gguf

D:\tools\llama.cpp\llama-server.exe `
  -m D:\text-to-sql\models\gguf\t2sql-q4_k_m.gguf `
  --port 8080 -c 4096
```

Then start the demo:

```powershell
$env:T2SQL_API_BASE = "http://127.0.0.1:8080/v1"
$env:T2SQL_API_MODEL = "t2sql-q4"
$env:T2SQL_SPIDER_DATABASES = "D:/text-to-sql/data/spider/database"
streamlit run app/demo.py
```

The UI accepts only generated `SELECT`/`WITH` statements, opens SQLite in immutable read-only mode, enables `query_only`, rejects multiple statements, and interrupts long-running queries.

## Result protocol

Run each model on all 1,034 Spider dev questions once. Keep greedy decoding, 256 output tokens, prompt construction, schema trimming, sample-row count, and evaluator constant. Report execution accuracy with bootstrap 95% CI, valid SQL, difficulty buckets (when supplied by the official evaluator), mean latency, token counts, cost, provider, model revision, and hardware. Compare every model on paired item outcomes with exact McNemar tests. Re-run the full set for merged, Q8_0, and Q4_K_M variants.

If a target is missed, write that plainly. Do not tune on Spider dev or silently discard a run.

# Text-to-SQL: fine-tune a small model, prove whether it pays off, serve it

**Result:** a fine-tuned Qwen2.5-Coder-1.5B reaches **61.43%** execution accuracy on the official Spider test set (53.05% untuned), runs on a laptop CPU with a 2.93 s median, and costs $0 to serve. The targets were committed before the results, and the ones that were missed are reported as missed.

This repository turns English questions into SQLite, evaluates answers by executing them, fine-tunes Qwen2.5-Coder-1.5B-Instruct with LoRA, prepares quantized GGUF export, and serves the model through a small Streamlit app.

## Demo

[Watch the 63-second Text-to-SQL demo](https://drive.google.com/file/d/1rVy6YfydEdTmbPMgTa4ORpx5-NWa3sNc/view?usp=sharing)

The demo runs the Q4_K_M model locally on a laptop CPU, generates SQL from a natural-language question, executes it read-only against SQLite, and displays the result and latency.

The experiment is deliberately falsifiable. Its four targets were committed before results:

| Hypothesis | Fixed target |
|---|---|
| H1: fine-tuning helps | at least +15 execution-accuracy points over the untuned 1.5B model |
| H2: it approaches a larger model | within 10 points of `openai/gpt-oss-20b` |
| H3: local serving is useful | $0 API cost and measured usable laptop CPU speed |
| H4: 4-bit survives | Q4_K_M loses no more than 3 points against the merged model |

All numbers below come from the saved Kaggle runs. Raw per-question predictions and model weights remain outside Git; the small summaries are committed under `results/`.

## V2 pre-registration and status

[`ROADMAP_V2.md`](ROADMAP_V2.md) froze the run-2 protocol before results were observed. Base, Run 1, Run 2, and Q4_K_M were scored on the same locked 2,147-example Spider test split with greedy decoding and the official test-suite exact-set evaluator. Raw rows, summaries, paired tests, and the generated target report are under `results/v2/`.

| Model | Execution accuracy (95% CI) | Official exact set | Valid SQL | Mean generation latency |
|---|---:|---:|---:|---:|
| Base Qwen | 53.05% (50.95–55.15%) | 37.45% | 77.41% | 1.42 s |
| Run 1 | 56.73% (54.63–58.78%) | 51.42% | 77.55% | 2.49 s |
| Run 2 | **58.78%** (56.68–60.83%) | **53.14%** | **78.20%** | 2.68 s |
| Run 2 Q4_K_M | 58.45% (56.36–60.50%) | 51.70% | **78.48%** | 2.89 s |

Base, Run 1, and Run 2 latency was measured on a Kaggle T4. Q4_K_M latency was measured on the laptop CPU; the separate 20-request demo benchmark had a 1.41-second median.

| Target | Result | Status |
|---|---|---|
| V1: Run 2 ≥ base +10 points and p < 0.05 | +5.73 points; McNemar p = 6.10×10⁻¹⁰ | **Missed** |
| V2: Run 2 beats Run 1 | +2.05 points; McNemar p = 0.0151 | **Met** |
| V3: Run 2 valid SQL ≥ base | 78.20% vs 77.41% | **Met** |
| V4: Q4 loses ≤3 points | −0.33 points (58.45% vs 58.78%) | **Met** |
| V5: laptop median latency <5 s | Q4_K_M median 1.41 s over 20 CPU requests | **Met** |

Run 2 produced a statistically reliable improvement, but the pre-registered +10-point effect-size target was not met and is reported as a miss. The largest difficulty gain over base was on extra-hard questions: 43.98% versus 32.77% (+11.20 points).

![Base, Run 1, and Run 2 execution accuracy by Spider difficulty](results/v2/accuracy_by_difficulty.png)

The local v2 foundation now includes one canonical Qwen chat-message builder for training/evaluation/demo, prompt-prefix identity tests, the pinned official Spider test-suite evaluator, explicit failure labels, tolerant execution comparison, resumable per-example evaluation, reproducibility hashes, a 5,000-example database-stratified split option, a 50-step smoke test, two-epoch training configuration, merge-equivalence checking, and a polished read-only demo.

Run 2 was trained on Kaggle with 5,000 examples, seed 42, identical train/inference chat templates, LoRA rank 16, and early stopping. It stopped at step 1,000 (epoch 1.6); the best checkpoint was step 400 with validation loss 0.1949. The evaluation files share data hash `43006965…9472da2` and report a Tesla T4, CUDA 13.0, Transformers 4.46.3, and PEFT 0.13.2.

## V3: execution-feedback repair

When a generated query fails in SQLite, the model sees the database error and tries again, up to twice. Before the first retry, an unknown table or column name is replaced by the closest real name in the schema, but only when the match is clear. Only the error text is used. The reference SQL is never an input, and a query that runs but returns the wrong answer is never retried. The plan ([`ROADMAP_V3.md`](ROADMAP_V3.md)) was committed before any result, and the repair variant was chosen on a 300-question Spider dev sample, not on the test set.

| Run 2 adapter, Kaggle T4, 2,147 official test questions | Execution accuracy | Valid SQL |
|---|---:|---:|
| Run 2, one attempt | 58.78% | 78.20% |
| Run 2 + repair | **61.43%** | **82.95%** |

Repair fixed 57 questions and broke none (exact paired McNemar p = 1.4×10⁻¹⁷), a gain of 2.65 points. Median latency on the T4 was 2.62 s. On dev, accuracy rose from 55.67% with no repair to 56.67%, 57.33% and 58.33% for one retry, two retries, and name snapping plus two retries. Repair is applied to 21.8% of test questions (the ones that failed to run) and fixes 21.8% of those.

On the laptop CPU with the Q4_K_M model through Ollama, the median was 2.93 s over 100 randomly drawn official test questions (mean 5.41 s, because a few questions need two retries). That sample is too small to quote an accuracy from. These numbers apply to the FP16 adapter; the 4-bit model was only timed, not re-scored on the full test set.

## Lightweight portfolio experiment

The first working release uses a fixed, database-safe subset: 2,500 training examples, 200 validation examples, and 200 Spider-dev test examples. It trains for one epoch at a 1,024-token maximum length and compares only the untuned and fine-tuned Qwen models. GPT-OSS baselines and GGUF quantization remain optional extensions after the core result is complete.

Create the subset after preparing the full Spider split:

```powershell
python scripts/make_portfolio_split.py `
  --source D:/text-to-sql/data/processed `
  --output D:/text-to-sql/data/processed_portfolio
```

For Kaggle, upload `project.zip` and `data.zip` as a private dataset, enable one T4 GPU, open `notebooks/train_kaggle.ipynb`, and run it in order. It performs a 10-step smoke test, the fixed baseline, one-epoch QLoRA training, fine-tuned evaluation, paired comparison, and artifact packaging. Interrupted evaluations preserve an `.partial` file and can continue with `--resume`.

## Results

Both models answered the same fixed 200 Spider-dev questions using greedy decoding and the same 2,400-character schema budget.

| Metric | Untuned Qwen | Fine-tuned Qwen | Change |
|---|---:|---:|---:|
| Execution accuracy | 50.5% | **53.0%** | **+2.5 points** |
| Bootstrap 95% CI | 43.5–57.5% | 46.0–60.0% | — |
| Normalized string exact match | 20.5% | **30.0%** | **+9.5 points** |
| Valid SQL | **75.5%** | 71.5% | −4.0 points |
| Mean generation latency | **0.97 s** | 1.95 s | +0.98 s |

The paired comparison had 16 fine-tuned-only wins and 11 baseline-only wins across 27 discordant examples. The exact two-sided McNemar p-value was **0.442**, so the execution-accuracy increase is not statistically significant at 0.05. The honest conclusion is that one-epoch QLoRA improved normalized SQL string agreement but did not establish a reliable execution-accuracy gain; it also reduced valid-SQL rate and increased latency.

Training used 2,500 examples for one epoch on a Kaggle T4. It completed 312 optimizer steps in **40 minutes 46 seconds**, with training loss **0.2086** and best observed validation loss **0.2252**. The LoRA adapter contains 18.46 million trainable parameters (1.18% of the 1.56B-parameter model) and is approximately 74 MB.

These are the original portfolio-subset results, not official Spider leaderboard scores. “Exact match” here is the repository's transparent normalized-string metric, not Spider's structural exact-set-match metric. The later V2 section above supersedes this limitation with the pinned official test-suite evaluator and a locked 2,147-example split.

One implementation limitation is retained for reproducibility: training tokenized the raw shared prompt, while Hugging Face evaluation wrapped that prompt in Qwen's chat template. The saved result remains valid for this exact pipeline, but a future pre-registered run should apply the same chat template during training and inference. No post-test retraining was performed.

## Local demo

The Streamlit demo selects a Spider SQLite database, generates schema-aware SQL with the local LoRA model, executes it read-only, and displays the result with model and SQL latency. This verified `college_2` example generated a valid grouped student count and ran read-only in SQLite (0.005 seconds). The screenshot is an early capture with the unmerged LoRA adapter, so its 25.17-second model latency is not representative: the merged Q4_K_M model answers in about 1.4 seconds (median over 20 requests) on the same laptop CPU.

![Streamlit text-to-SQL demo showing a successful query and result table](docs/images/streamlit-demo.png)

## What is implemented

- deterministic Spider loading and a seeded 5% validation split by database;
- one canonical v2 chat-message format shared by training, evaluation, and the demo;
- Hugging Face and OpenAI-compatible model adapters;
- read-only SQLite execution, a five-second progress timeout, ordered/unordered result comparison, valid-SQL rate, bootstrap confidence intervals, and an exact paired McNemar test;
- resumable raw runs with incremental checkpoints and cost/latency/token logging;
- Kaggle LoRA notebooks with smoke tests, SQL-completion-only loss, checkpoint resume, baseline, training, evaluation, comparison, and artifact packaging (Run 1 used QLoRA; Run 2 used FP16 LoRA);
- Q4_K_M/Q8_0 export commands for llama.cpp;
- a local Streamlit demo for bundled Spider databases or uploaded SQLite files;
- the pinned official Spider exact-set evaluator and difficulty labels;
- explicit syntax/schema/timeout/empty/wrong-result failure categories;
- execution-feedback repair (`--repair A|B|C`) with schema-name snapping, chosen on a dev sample, and a Kaggle notebook (`notebooks/text_to_sql_v3_repair_kaggle.ipynb`) that reproduces the v3 run;
- unit tests, linting, and CI that need neither a GPU nor an API key.

The training, locked full-set evaluations, Q4_K_M conversion, and laptop CPU benchmark are complete. Q4_K_M retained 58.45% execution accuracy, only 0.33 points below the merged Run-2 model, and the demo benchmark reached 1.41 seconds median latency. V2 to V5 are met and V1 is missed. The optional GPT-OSS reference is not required for V1–V5.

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
  --train-json "$env:T2SQL_DATA_DIR/spider/train_others.json" `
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

Execution-feedback repair on a model served by Ollama or any OpenAI-compatible server (`A` = one retry, `B` = two, `C` = name snapping plus two retries):

```powershell
python scripts/eval_model.py `
  --backend api `
  --base-url http://127.0.0.1:11434/v1 `
  --model t2sql-q4 `
  --examples D:/text-to-sql/data/processed_v2/official_test.jsonl `
  --databases D:/text-to-sql/data/spider/test_database `
  --official-tables-json D:/text-to-sql/data/spider/test_tables.json `
  --repair C `
  --output results/raw/v3-repair-c.jsonl
```

The runner refuses to overwrite an existing scored run. OpenRouter use is rejected unless both a provider and positive `OPENROUTER_BUDGET_USD` are present. It checks reported spend before each subsequent request; set an account-level provider budget too, because no client can prevent a single request from exceeding a tiny remaining balance.

Compare paired outcomes:

```powershell
python scripts/compare_runs.py results/raw/fine-tuned.jsonl results/raw/base.jsonl
```

## Fine-tune

Open `notebooks/train_kaggle.ipynb` in a Kaggle T4 runtime. The notebook pins compatible packages, uses the fixed seed/config, masks prompt tokens from the loss, reserves tokens for every SQL completion, evaluates only on the database-disjoint validation set, and saves resumable checkpoints plus the final adapter. Do not use the test subset for configuration choices.

Evaluate the adapter with `--backend hf --adapter <adapter-path>` and the same remaining arguments as the untuned run.

Merge it before GGUF conversion:

```powershell
python scripts/merge_adapter.py `
  --adapter D:/text-to-sql/models/adapter `
  --output D:/text-to-sql/models/merged
```

## Limitations

- Spider is a benchmark with clean schemas, not production data, so these scores do not transfer directly to a real company database.
- Repair only helps queries that fail to run. It fixes about 22% of those, and it never retries a query that runs but returns the wrong answer.
- The 4-bit model was scored on the full test set in v2 and only timed in v3. The v3 accuracy applies to the FP16 adapter.
- The model has 1.5B parameters. It is far below large models on hard, multi-table questions (extra-hard accuracy is the weakest row in the difficulty table).

## Export and serve locally

The completed portfolio release can serve the adapter directly without merging or quantizing it. Install the local serving dependencies, start the API in one PowerShell window, and then start Streamlit in another:

```powershell
python -m pip install -e ".[demo,serve]"
python scripts/serve_hf.py `
  --adapter D:/text-to-sql/models/qwen-1.5b-lora `
  --port 8080
```

The first launch downloads the Qwen base weights. CPU inference is supported but slower than CUDA.

```powershell
$env:T2SQL_API_BASE = "http://127.0.0.1:8080/v1"
$env:T2SQL_API_MODEL = "t2sql-lora"
$env:T2SQL_SPIDER_DATABASES = "D:/text-to-sql/data/spider/database"
streamlit run app/demo.py
```

GGUF remains an optional local-CPU optimization:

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

## Optional full research protocol

Run each model on all 1,034 Spider dev questions once. Keep greedy decoding, 256 output tokens, prompt construction, schema trimming, sample-row count, and evaluator constant. Report execution accuracy with bootstrap 95% CI, valid SQL, difficulty buckets (when supplied by the official evaluator), mean latency, token counts, cost, provider, model revision, and hardware. Compare every model on paired item outcomes with exact McNemar tests. Re-run the full set for merged, Q8_0, and Q4_K_M variants.

If a target is missed, write that plainly. Do not tune on Spider dev or silently discard a run.

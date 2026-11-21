# Text-to-SQL: fine-tune a small model, prove it pays off, serve it

## What we're building

A small open model that turns plain-English questions into SQL, fine-tuned by us and measured honestly against big models. Then we serve it on a laptop CPU and show it in a small demo app.

**The question this project answers:** *when is fine-tuning a small model better than prompting a big one?* We answer it with numbers for **accuracy, cost and speed**.

**A standalone project:** it doesn't depend on, or change, any other repo.

## Claims to test, with targets set before any result

| # | Claim | Target |
|---|---|---|
| H1 | Fine-tuning helps a lot | Fine-tuned model ≥ **+15 points** execution accuracy over the same model untuned |
| H2 | It gets close to big models | Within **10 points** of `gpt-oss-20b` on the same questions and prompt |
| H3 | It's much cheaper and fast enough | Runs locally for $0 in API fees, at a usable speed on a laptop CPU (measured, not assumed) |
| H4 | It still works quantized | 4-bit GGUF loses ≤ **3 points** compared with the full model |

If a target is missed, we report that plainly. A missed target is still a result.

## How

### 1. Data: the Spider benchmark
- **Spider 1.0:** a public text-to-SQL benchmark of about 8,600 training questions and **1,034 dev questions** over about 200 SQLite databases.
  - The dev set's **20 databases never appear in training**, so the score measures generalization.
  - License: CC BY-SA 4.0.
- **Splits, set before training:**
  - **train:** Spider train, minus a **validation set of about 5% of the training databases**, split *by database* so validation questions never share a database with training.
  - **validation:** the only data used for choosing settings and early stopping.
  - **test = Spider dev:** used **once per model**, never for tuning.
- **Prompt, the same for every model:** the database schema as `CREATE TABLE` statements (column types, primary and foreign keys, plus 3 example rows per table), then the question, then "SQL:".
  - We measure prompt lengths first; schemas too long for the context are trimmed the same way for every model.

### 2. Evaluation harness, built and tested before any model
- **Execution accuracy:** run the predicted and the reference SQL on the real database, and compare the returned rows.
  - Order matters only if the reference has `ORDER BY`.
  - Timeout 5 s, read-only connection.
  - We use the standard Spider test-suite evaluation, so scores are comparable with published work.
- **Also reported:**
  - share of valid SQL;
  - accuracy by Spider difficulty (easy, medium, hard, extra);
  - tokens, latency and cost per query.
- **Statistics:** each model answers the same 1,034 questions, so models are compared with a **paired McNemar test**, plus **bootstrap 95% confidence intervals** for each accuracy.
- **Sanity check:** reference SQL scored against itself must give 100%. Unit tests cover the result comparison on a tiny database.

### 3. Baselines, run with the identical prompt
| Model | Where it runs | Why |
|---|---|---|
| Base model, untuned (Qwen2.5-Coder-1.5B-Instruct) | Colab GPU | The "before" for H1 |
| `openai/gpt-oss-20b` | OpenRouter, provider pinned | The mid-size target for H2 |
| `openai/gpt-oss-120b` | OpenRouter, pinned to Prime Intellect | The big-model ceiling |

- **Settings:** greedy decoding (temperature 0) and at most 256 new tokens; the SQL is pulled out of the reply by one shared function.
- **API cost:** a hard cap via `OPENROUTER_BUDGET_USD`, expected under **$0.20** in total.

### 4. Fine-tuning (QLoRA on free Colab)
- **Base model: Qwen2.5-Coder-1.5B-Instruct.** It's trained on code and is Apache-2.0 licensed; confirm on the model card. The 3B model may be tried later only if its license fits.
- **QLoRA settings:**
  - 4-bit NF4 weights;
  - LoRA rank 16, alpha 32, dropout 0.05, on all linear layers;
  - learning rate 2e-4 with cosine decay;
  - 2–3 epochs, with early stopping on validation loss;
  - loss on the SQL answer only, not the prompt.
- **Runs** on a Colab T4 in roughly 2–4 hours per run. The adapter is saved to Google Drive.
- **Reproducible:** a config file, fixed seeds, pinned library versions and a logged training curve.

### 5. Serving it locally
- **Packaging:** merge the LoRA adapter into the model, convert to **GGUF** with llama.cpp, then quantize to **Q4_K_M** and **Q8_0**.
- **Running:** serve it with llama.cpp's server or Ollama, both of which offer an OpenAI-compatible API.
- **Measured:**
  - **accuracy after quantization (H4):** re-run the full dev set;
  - **speed on this laptop:** latency and tokens per second;
  - **file size.**

### 6. Demo app
- **What it does:** a small Streamlit app. Pick one of the Spider dev databases (or upload a SQLite file), ask a question, and see the generated SQL, the result table, and how long it took.
- **How it runs:** against the local quantized model. Queries run on a **read-only** connection with a timeout, so a bad query can't change or hang anything.
- **Screenshots** of it go in the README.

## Repo layout

```
text-to-sql/
├── PLAN.md                 # this file
├── README.md               # results, charts and how to reproduce
├── configs/                # train.yaml, eval.yaml
├── t2sql/
│   ├── data.py             # Spider loading, splits by database
│   ├── schema.py           # schema → CREATE TABLE prompt text
│   ├── prompts.py          # one prompt for every model
│   ├── extract.py          # pull SQL out of a model reply
│   ├── evaluate.py         # execution accuracy, difficulty, statistics
│   └── models.py           # Hugging Face local, OpenAI-compatible API, llama.cpp
├── app/demo.py             # Streamlit demo: ask a database a question
├── notebooks/train_colab.ipynb   # QLoRA training on Colab
├── scripts/                # prepare_data, run_baseline, eval_model, export_gguf
├── results/                # committed JSON summaries and charts (no raw data)
├── tests/                  # schema, prompt, extraction and evaluation tests
└── .github/workflows/ci.yml # lint and tests (no GPU, no API calls)
```

Data, models and caches stay **git-ignored, on drive D:**.

## Phases

| Phase | Work | Done when | Time |
|---|---|---|---|
| 0 | Repo, Python environment on D:, free disk space, move caches off C: | Imports work, at least 20 GB free | ½ day |
| 1 | Data preparation and evaluation harness | Reference SQL scores 100% against itself; tests pass | 1 day |
| 2 | Baselines (untuned model, gpt-oss-20b, gpt-oss-120b) | 3 scored runs on 1,034 dev questions, with cost logged | 1 day |
| 3 | QLoRA fine-tuning on Colab | Adapter saved; training curve logged | 1–2 days |
| 4 | Evaluate the fine-tuned model | Dev accuracy with confidence intervals and McNemar tests vs every baseline | ½ day |
| 5 | GGUF quantization and local serving | Accuracy after quantization, CPU speed and file size measured | 1–2 days |
| 6 | Demo app | Ask a dev database a question and get SQL plus a result from the local model | 1 day |
| 7 | README, charts, CI | Results reproducible from the README | 1 day |

**Total: about 6–9 working days.**

## Rules we keep
- **The dev set is the test set:** never used for training or choosing settings, and each model is scored on it once.
- **Same prompt, decoding and evaluation** for every model.
- **Report every run,** including misses, and state targets before results, as above.
- **API keys** stay in git-ignored `.env`, and every paid run has a spending cap.
- **Commits:** local, with no Claude attribution. The user pushes.

## Risks
| Risk | Mitigation |
|---|---|
| Drive C: is full | Hugging Face cache, models and data all on D: (`HF_HOME`); free space first |
| Colab GPU not available | Retry later; the 1.5B model also fits a smaller GPU; adapters saved to Drive between sessions |
| Windows blocks native libraries (llama.cpp) | Try a prebuilt binary or Ollama; otherwise measure CPU speed on Colab and say so |
| Schemas longer than the context | Measure first; trim the schema the same way for every model |

## Needs your OK along the way
1. **Downloading Spider:** I'll give the source and size before downloading.
2. **Training:** you run the Colab notebook; I prepare it.
3. **The paid baseline runs on OpenRouter:** each has a cap.
4. **Installing llama.cpp or Ollama** for local serving.

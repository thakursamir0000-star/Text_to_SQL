# Text-to-SQL v2: the plan to make it a top-3 project

## Goal

Turn run 1's null result (+2.5 points execution accuracy, p = 0.44) into a **clear, honestly measured result**. Then add the things that make the project stand out: a big-model reference, fast local serving, a polished demo, and error analysis.

**Fixed before any v2 result (pre-registered):**

| ID | Claim | Target |
|---|---|---|
| V1 | Fine-tuning helps | Run 2 at least **+10 points** execution accuracy over the base model, McNemar p < 0.05 |
| V2 | It fixes run 1 | Run 2 beats run 1 on the same questions |
| V3 | Valid SQL recovers | Run 2's valid-SQL rate ≥ the base model's |
| V4 | Quantization is cheap | GGUF Q4 loses ≤ 3 points against the merged model |
| V5 | Usable speed | Demo answer under 5 s on the laptop CPU (measured) |

If a target is missed, the README says so.

**Test set:** the **official Spider test set** (`test.json` and `test_database`, about 2,100 questions on databases never seen in training). It has never been used. Each model is scored on it **once**; the 200 dev questions from run 1 are not used to judge run 2.

---

## Phase A: fixes (1 day, local)

1. **One prompt format** (`t2sql/prompts.py`)
   - A single `build_messages()` function with Qwen's chat template, used by training (`scripts/train.py`), evaluation (`t2sql/models.py`) and the demo.
   - A test that the training prefix and the inference prefix are byte-for-byte identical.
2. **Official evaluator**
   - Vendor the Spider test-suite evaluator, with its license and the commit recorded.
   - It provides **exact-set match** and **difficulty** (easy, medium, hard, extra) for every question.
   - Keep the execution checker, scoring regardless of column order and with a small decimal tolerance.
3. **SQL extraction and failure types**
   - Read run 1's invalid queries and fix how SQL is pulled out of the reply.
   - Label each failure: syntax error, unknown table or column, wrong result, timeout, empty output.
4. **Resumable evaluation:** save each answer as it's scored, with `--resume`, so a Kaggle timeout loses nothing.
5. **Reproducibility:** every result file records the seed, model revision, library versions, hardware, config hash and data-split hash.
6. **Tests and CI:** prompt identity, evaluator wrapper, extraction, failure labels, resume. All of them run without a GPU or an API key.

## Phase B: run 2 training (Kaggle T4, about 1.5–2 h GPU)

| Setting | Run 1 | Run 2 |
|---|---|---|
| Prompt format | raw text (mismatch) | **chat template, identical to evaluation** |
| Training examples | 2,500 | **about 5,000** (seeded, spread across databases) |
| Epochs | 1 | **2**, best checkpoint chosen by **validation loss** |
| Maximum length | 1,024 | 1,024 (prompt trimmed, SQL answer kept) |
| LoRA | r 16, alpha 32, all linear layers | same |
| Learning rate | 2e-4, cosine | same, with 3% warmup |

- **Smoke test first:** 50 steps, to check the loss falls and memory fits.
- **Checkpoints** every 200 steps, with resume from checkpoint.
- **Saved:** the training-curve CSV, an `adapter_config` copy, and a checksum of the Kaggle output.

## Phase C: evaluation (Kaggle, about 45 min GPU, plus an optional $0.05)

On the official test set, with the same prompt, greedy decoding and 256 new tokens for every model:

1. Base Qwen2.5-Coder-1.5B.
2. Run 1 adapter.
3. Run 2 adapter.
4. *(Optional)* `openai/gpt-oss-120b` on OpenRouter, pinned provider, with a hard cap `OPENROUTER_BUDGET_USD=0.10`.

**Reported:**
- **Accuracy:** execution accuracy with a 95% confidence interval, official exact-set match, and valid-SQL rate.
- **Breakdowns:** by difficulty, and the failure types.
- **Speed and cost:** latency, tokens, and cost per 1,000 queries.
- **Comparisons:** paired McNemar tests for base vs run 2, run 1 vs run 2, and run 2 vs gpt-oss-120b.

## Phase D: fast local serving (½ day)

1. Merge the adapter (`scripts/merge_adapter.py`) and check the merged model gives the same answers as base + adapter on 50 questions.
2. Convert to GGUF and quantize to Q4_K_M (llama.cpp). If Windows blocks it, build on Kaggle and download only the `.gguf` file.
3. Score Q4 on the test set (V4), and measure CPU latency and tokens per second on the laptop (V5).

## Phase E: demo polish (½ day)

- **Columns:** real names from the query (not `0` and `1`).
- **Context:** a "tables used" view (tables referenced by the SQL, highlighted in the schema).
- **Validation before running:** `EXPLAIN QUERY PLAN`, with clear errors for invalid or non-read-only SQL.
- **Performance:** the model cached once (`st.cache_resource`); the GGUF model by default, transformers as a fallback.
- **Safety:** read-only connection, 5 s timeout, a row limit for display, and uploaded files cleaned up.
- **Example questions** per database, plus model and speed info in the sidebar.

## Phase F: README and portfolio (½ day)

- **Results table:** base, run 1, run 2, optionally gpt-oss-120b, and Q4. Confidence intervals and p-values, with targets V1–V5 marked met or missed.
- **Charts:** training and validation loss; accuracy by difficulty.
- **Error analysis:** 5 typical failures with an explanation each.
- **Cost and speed table:** fine-tuned local vs API model.
- **"What I learned":** the run-1 format bug and how it was found and fixed.
- **New screenshots and reproduction commands.**
- **Resume bullet** (filled in from real numbers only).

---

## Timeline

| Phase | Where | Time |
|---|---|---|
| A. Fixes | Local | 1 day |
| B. Run 2 training | Kaggle (user runs) | about 2 h GPU |
| C. Evaluation | Kaggle and OpenRouter | about 1 h |
| D. Fast serving | Local / Kaggle | ½ day |
| E. Demo polish | Local | ½ day |
| F. README | Local | ½ day |
| **Total** | | **about 3–4 working days**, about 3 h of GPU |

Kaggle is preferred: 30 free GPU hours a week and 12-hour sessions. On Colab, add about a day for disconnects.

## Rules

- **Targets fixed before results.** The test set is scored once per model, and nothing is tuned on it.
- **Same prompt, decoding and evaluator** for every model.
- **Report everything,** including misses and run 1.
- **Keys:** in `.env` only, and every paid run has a cost cap.
- **Commits:** local, with no Claude attribution. The user pushes.

## Done when

- V1–V5 are each reported as met or missed, with evidence.
- The demo answers in seconds with correct column names.
- CI passes; the README reproduces every number.
- If V1 is met, the project is top-3 for AI Engineer roles.

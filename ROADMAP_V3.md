# Text-to-SQL v3: execution-feedback repair (pre-registered plan)

Written and committed **before any v3 result exists**. The targets below do not change after results.

## Question

Run 2's Q4_K_M model (the one the demo serves) fails on about 41% of the official Spider test questions. About 21% of all questions are **invalid SQL**: 267 unknown columns, 178 unknown tables, 16 syntax errors and 1 timeout. The model invents names that are not in the schema, and the database says exactly what is wrong.

**Can feeding the database's error message back to the same model fix a useful share of those, without retraining and without making answers too slow?**

## Baseline (fixed, already measured)

| System | Execution accuracy | Valid SQL | Mean latency |
|---|---|---|---|
| Run 2, merged, Q4_K_M, one attempt (`results/v2/v2-q4.summary.json`) | 58.45% (1,255 / 2,147) | 78.48% | 2.89 s per question |

The same 2,147 questions, the same schema prompt (3 sample rows per table, trimmed to 2,400 characters), the same greedy decoding with 256 new tokens, and the same 5 s query timeout apply to every variant.

## The three variants (the only ones that will be tried)

| Variant | What happens when the first SQL fails to execute |
|---|---|
| A: repair x1 | Ask the model once more, showing it its previous SQL and the database error. |
| B: repair x2 | The same, up to two retries, each showing the latest SQL and error. |
| C: snap + repair x2 | First deterministically replace an unknown column or table name with its closest real name in the schema (only when one name is clearly closest), re-run, and use model repair x2 only if it still fails. |

Rules for all variants:
- **Only the database's error text is used.** The reference SQL and the expected rows are never shown to the model or used to decide whether to retry.
- A retry happens only when execution raises an error or times out. A query that runs but returns the wrong rows is not retried (the system cannot know it is wrong).
- The first attempt uses exactly the existing prompt. No retraining and no new weights.
- Latency counts every attempt.

## How the variant is chosen (no test data involved)

1. **Tune on a fixed sample of Spider dev.** 300 questions drawn with seed 42 from `dev.json`. Spider dev databases never appear in training, and none of the training data used for the adapters comes from dev. Each variant is run once on this sample.
2. **Choose** the variant with the highest dev-sample execution accuracy whose median latency is at most 5 s. On a tie, choose the simpler variant (A, then B, then C).
3. **Run the chosen variant once** on the locked official test set (2,147 questions). The test set is never used to choose or adjust anything.

## Targets, fixed now

| ID | Claim | Target |
|---|---|---|
| R1 | Repair helps | Execution accuracy at least **+2.0 points** over the baseline (60.45% or higher), with exact paired McNemar p < 0.05 against the baseline on the same 2,147 questions |
| R2 | Fewer invalid queries | Valid-SQL rate at least **85%** (the baseline is 78.48%) |
| R3 | Still fast | Median per-question latency on the laptop CPU, including retries, **under 5 s** |

Also reported, with no target: the share of questions that needed repair, the share of those repaired successfully, the mean number of attempts, and the questions that were correct before and wrong now.

## Honest limits, stated in advance

- A query that runs but is wrong is not detected, so repair cannot touch the roughly 20% of wrong-result answers.
- The adapter was trained on single-turn prompts, so the repair prompt is a new format for it. If it follows the repair prompt poorly, variant C's deterministic step may do most of the work, and the results will say which.
- If a target is missed, the README reports it as missed, as it does for v1's +10-point target.

## Work

| Step | Output |
|---|---|
| 1 | `t2sql/repair.py` (repair prompt, name snapping) and an option in `scripts/eval_model.py`, with tests that need no GPU or model |
| 2 | Run A, B and C once each on the 300-question dev sample (local llama.cpp server, CPU) |
| 3 | Run the chosen variant once on the locked test set, and compare with the baseline (paired McNemar) |
| 4 | README and `results/v3/` with the three targets marked met or missed, then commit |

About 1 day, mostly waiting for CPU runs, and no cost.

---

## Addendum (written 2026-11-29, before any variant result exists)

The plan above assumed the 4-bit model on the laptop CPU. That would need the laptop running for about 4 hours, so the runs move to a free Kaggle T4. This addendum changes only where the runs happen and what they are compared with. Nothing about the variants, the dev sample, the selection rule or the target sizes changes.

What happened before this addendum: a laptop run of the no-repair reference on the dev sample was started and stopped at 152 of 300 rows. No variant (A, B or C) had run, nothing from that run was used, and no test question was scored.

| Item | Original plan | Now |
|---|---|---|
| Where | Laptop CPU, Q4_K_M via a local server | Kaggle T4, Hugging Face backend |
| Model | Run 2 merged, Q4_K_M | Run 2 adapter on the FP16 base (the same fine-tuned weights, not 4-bit) |
| Baseline for R1 and the paired test | Q4_K_M, 58.45% | **Run 2, 58.78%** (`results/v2/v2-run2.jsonl`), measured on the same kind of Kaggle T4 setup, same 2,147 questions, same prompt |
| R1 | At least +2.0 points over 58.45% | **At least +2.0 points over 58.78%, so 60.78% or higher**, with exact paired McNemar p < 0.05 against Run 2 |
| R2 | Valid SQL at least 85% | Unchanged (Run 2's valid-SQL rate is 78.20%) |
| R3 | Median latency under 5 s on the laptop | **Measured separately after the test run**: the chosen variant with the Q4_K_M model on the laptop CPU, over at least 100 official test questions. Reported as met or missed. GPU latency on Kaggle is not used for R3. |
| Variant choice | By dev accuracy, median latency at most 5 s | Unchanged, and now done by `scripts/choose_repair_variant.py` (the latency check on Kaggle is only a sanity limit) |

Everything else is as written above: only the database's error text is used, no reference SQL is shown to the model, a query that runs but is wrong is never retried, the variant is chosen on the 300-question dev sample only, and the chosen variant is run once on the locked 2,147-question test set.

Stated limit: these results apply to the FP16 adapter model. They say nothing about the 4-bit model beyond what R3's laptop sample shows. If repair helps, checking that it also helps the 4-bit model is a separate follow-up, like V4 was.

## Results (Kaggle T4, FP16 adapter, variant chosen on dev only)

Dev sample (300 questions): none 55.67%, A 56.67%, B 57.33%, **C 58.33%**. The rule chose C (snap + repair x2, median latency 2.74 s).
Locked test run (2,147 questions, run once): **61.43%** against Run 2's 58.78%, +2.65 points. Valid SQL 82.95% (Run 2: 78.20%).
Paired exact McNemar: 57 questions fixed, 0 broken, p = 1.4e-17. Median latency on the T4: 2.62 s.

| Target | Result |
|---|---|
| R1: at least 60.78% and p < 0.05 | **Met** (61.43%, p < 0.001) |
| R2: valid SQL at least 85% | **Missed** (82.95%) |
| R3: laptop Q4 median under 5 s | **Met** (median 2.93 s, mean 5.41 s, 100 random official test questions, Q4 via Ollama, CPU) |

Files: `results/v3/chosen.json`, `run2-vs-v3.json`, `v3-*.summary.json`.

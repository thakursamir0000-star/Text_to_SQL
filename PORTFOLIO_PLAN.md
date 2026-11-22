# Lightweight portfolio release

This is the first release target. The broader research plan remains in `PLAN.md` as optional future work.

## Fixed protocol

- Base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- Dataset: Spider 1.0
- Train: 2,500 examples selected with seed 42
- Validation: 200 examples from databases absent from training
- Test: 200 fixed Spider-dev examples; identical for baseline and fine-tuned evaluation
- Training: one epoch, QLoRA NF4, LoRA rank 16/alpha 32/dropout 0.05
- Maximum length: 1,024 tokens
- Batch size: 1; gradient accumulation: 8
- Decoding: greedy, at most 256 new tokens
- Primary metric: execution accuracy
- Secondary metrics: normalized exact match, valid SQL rate, latency, bootstrap 95% CI

The exact selected IDs, source indices, database IDs, and source hashes are recorded in `data/processed_portfolio/manifest.json` inside the external data archive.

## Required stages

1. Run the 10-step Kaggle smoke test.
2. Evaluate the untuned model on the fixed 200 examples.
3. Train the adapter for one epoch.
4. Evaluate the adapter on the same 200 examples.
5. Run the paired McNemar comparison.
6. Download the adapter and result files.
7. Run and capture the Streamlit demo.
8. Put actual results and screenshots in the README.

GPT-OSS comparisons, full 1,034-question evaluation, and GGUF quantization are optional extensions. No metric is claimed until its run finishes.

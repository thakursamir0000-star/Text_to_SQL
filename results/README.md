# Results

This directory contains the actual lightweight portfolio-run summaries:

- `baseline.summary.json`: untuned Qwen on the fixed 200-example test subset;
- `finetuned.summary.json`: one-epoch QLoRA adapter on the identical subset;
- `comparison.json`: paired exact McNemar comparison, with fine-tuned as model A;
- `training_summary.json`: final Hugging Face training metrics;
- `kaggle_artifact.sha256`: checksum of the downloaded result-and-adapter ZIP;
- `hypotheses.json`: the original broader research targets, retained for transparency.

Raw JSONL predictions and model weights are intentionally ignored by Git. The measured execution increase was 2.5 points with p=0.442, so it is reported as inconclusive rather than as a proven improvement.

## V2 official-test run

`v2/` contains the locked 2,147-example summaries, paired McNemar comparisons, target report, difficulty chart, and representative error analysis. Run 2 reached 58.78% execution accuracy, versus 53.05% for base and 56.73% for Run 1. V1 missed its pre-registered +10-point threshold despite p = 6.10×10⁻¹⁰; V2 and V3 passed. V4 and V5 remain pending until GGUF and laptop benchmarks are run. Raw `v2/*.jsonl` files remain local and are ignored by Git.

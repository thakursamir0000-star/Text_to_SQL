# Results

This directory contains the actual lightweight portfolio-run summaries:

- `baseline.summary.json`: untuned Qwen on the fixed 200-example test subset;
- `finetuned.summary.json`: one-epoch QLoRA adapter on the identical subset;
- `comparison.json`: paired exact McNemar comparison, with fine-tuned as model A;
- `training_summary.json`: final Hugging Face training metrics;
- `kaggle_artifact.sha256`: checksum of the downloaded result-and-adapter ZIP;
- `hypotheses.json`: the original broader research targets, retained for transparency.

Raw JSONL predictions and model weights are intentionally ignored by Git. The measured execution increase was 2.5 points with p=0.442, so it is reported as inconclusive rather than as a proven improvement.

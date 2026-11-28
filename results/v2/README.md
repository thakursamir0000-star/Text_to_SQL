# V2 locked evaluation artifacts

The base, Run-1, Run-2, and Q4 raw files each contain 2,147 aligned predictions from the same Spider test split. Base, Run 1, and Run 2 share data hash `43006965cb060523d248df23957580796dc2b35791fd31a9b23965f7d9472da2`; Q4 alignment was independently checked with zero mismatches.

- `v2-base.summary.json`: untuned Qwen2.5-Coder-1.5B-Instruct.
- `v2-run1.summary.json`: the original Run-1 adapter.
- `v2-run2.summary.json`: the 5,000-example Run-2 adapter.
- `v2-q4.summary.json`: full 2,147-example Q4_K_M laptop CPU evaluation.
- `q4_artifact.json`: Q4_K_M file size, checksum, and conversion provenance.
- `q4_cpu_benchmark.json`: 20-request laptop CPU latency benchmark for Q4_K_M.
- `base-vs-run2.json` and `run1-vs-run2.json`: paired exact McNemar tests.
- `targets.json`: automatic V1–V5 status report.
- `accuracy_by_difficulty.png`: execution accuracy by official Spider difficulty.
- `error_analysis.md`: representative Run-2 failures with explanations.

Raw JSONL predictions are retained locally for audit and ignored by Git. V4 is supported by the full Q4_K_M summary, and V5 by the laptop benchmark; both targets are met.

# V2 locked evaluation artifacts

All three raw files contain 2,147 aligned predictions from the same Spider test split. Their summaries share data hash `43006965cb060523d248df23957580796dc2b35791fd31a9b23965f7d9472da2`.

- `v2-base.summary.json`: untuned Qwen2.5-Coder-1.5B-Instruct.
- `v2-run1.summary.json`: the original Run-1 adapter.
- `v2-run2.summary.json`: the 5,000-example Run-2 adapter.
- `base-vs-run2.json` and `run1-vs-run2.json`: paired exact McNemar tests.
- `targets.json`: automatic V1–V5 status report.
- `accuracy_by_difficulty.png`: execution accuracy by official Spider difficulty.
- `error_analysis.md`: representative Run-2 failures with explanations.

Raw JSONL predictions are retained locally for audit and ignored by Git. V4 and V5 are intentionally pending rather than inferred without GGUF and laptop benchmark artifacts.

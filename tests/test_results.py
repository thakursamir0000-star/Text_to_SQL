import json
from pathlib import Path

RESULTS = Path(__file__).parents[1] / "results"


def test_committed_summaries_are_consistent():
    baseline = json.loads((RESULTS / "baseline.summary.json").read_text())
    finetuned = json.loads((RESULTS / "finetuned.summary.json").read_text())
    comparison = json.loads((RESULTS / "comparison.json").read_text())

    assert baseline["count"] == finetuned["count"] == 200
    assert baseline["execution_accuracy"] == 0.505
    assert finetuned["execution_accuracy"] == 0.53
    assert comparison["a_only"] - comparison["b_only"] == 5
    assert comparison["discordant"] == 27

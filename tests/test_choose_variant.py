"""Tests for the pre-registered variant-selection rule (ROADMAP_V3.md). No model or data needed."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.choose_repair_variant import choose


def summary(accuracy, latency=2.0):
    return {"execution_accuracy": accuracy, "median_latency_seconds": latency, "valid_sql_rate": 0.8}


def test_highest_dev_accuracy_wins():
    assert choose({"none": summary(0.60), "A": summary(0.62), "B": summary(0.64), "C": summary(0.63)}) == "B"


def test_a_tie_goes_to_the_simpler_variant():
    assert choose({"none": summary(0.6), "A": summary(0.65), "B": summary(0.65), "C": summary(0.65)}) == "A"
    assert choose({"none": summary(0.6), "A": summary(0.62), "B": summary(0.66), "C": summary(0.66)}) == "B"


def test_a_variant_over_the_latency_limit_is_not_eligible():
    assert choose({"none": summary(0.6), "A": summary(0.62), "B": summary(0.70, latency=5.1), "C": summary(0.66)}) == "C"
    assert choose({"A": summary(0.6, latency=5.0)}) == "A"  # exactly at the limit is allowed


def test_the_reference_is_never_chosen():
    assert choose({"none": summary(0.99), "A": summary(0.5)}) == "A"


def test_no_eligible_variant_stops_the_run():
    with pytest.raises(SystemExit):
        choose({"none": summary(0.6), "A": summary(0.7, latency=9.0)})


def test_the_script_reads_summary_files_and_writes_the_decision(tmp_path):
    for name, accuracy in {"none": 0.60, "A": 0.61, "B": 0.64, "C": 0.62}.items():
        (tmp_path / f"v3-dev-{name}.summary.json").write_text(json.dumps(summary(accuracy)), encoding="utf-8")
    output = tmp_path / "chosen.json"
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-m", "scripts.choose_repair_variant", "--directory", str(tmp_path), "--output", str(output)],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert json.loads(done.stdout)["chosen"] == "B"
    assert json.loads(output.read_text(encoding="utf-8"))["chosen"] == "B"

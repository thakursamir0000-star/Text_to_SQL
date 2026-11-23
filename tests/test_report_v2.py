import json
import runpy
from pathlib import Path


def test_report_v2_marks_targets_from_artifacts(tmp_path, monkeypatch):
    def write_json(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    base_summary = write_json("base.summary.json", {"execution_accuracy": 0.5, "valid_sql_rate": 0.7})
    run1_summary = write_json("run1.summary.json", {"execution_accuracy": 0.53, "valid_sql_rate": 0.68})
    run2_summary = write_json("run2.summary.json", {"execution_accuracy": 0.7, "valid_sql_rate": 0.75})
    rows = [("db", f"q{i}") for i in range(20)]

    def write_raw(name, outcomes):
        path = tmp_path / name
        path.write_text(
            "".join(
                json.dumps({"db_id": db, "question": question, "correct": correct}) + "\n"
                for (db, question), correct in zip(rows, outcomes)
            ),
            encoding="utf-8",
        )
        return path

    base_raw = write_raw("base.jsonl", [False] * 20)
    run1_raw = write_raw("run1.jsonl", [True] * 6 + [False] * 14)
    run2_raw = write_raw("run2.jsonl", [True] * 14 + [False] * 6)
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "report_v2.py",
            "--base-summary",
            str(base_summary),
            "--run1-summary",
            str(run1_summary),
            "--run2-summary",
            str(run2_summary),
            "--base-raw",
            str(base_raw),
            "--run1-raw",
            str(run1_raw),
            "--run2-raw",
            str(run2_raw),
            "--output",
            str(output),
        ],
    )
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts" / "report_v2.py"),
        run_name="__main__",
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["targets"]["V1"]["status"] == "met"
    assert report["targets"]["V2"]["status"] == "met"
    assert report["targets"]["V3"]["status"] == "met"
    assert report["targets"]["V4"]["status"] == "pending"

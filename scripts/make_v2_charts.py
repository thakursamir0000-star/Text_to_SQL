from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create v2 training and difficulty charts")
    parser.add_argument("--training-curve", type=Path)
    parser.add_argument(
        "--summary",
        action="append",
        nargs=2,
        metavar=("LABEL", "PATH"),
        required=True,
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    args.output_directory.mkdir(parents=True, exist_ok=True)
    if args.training_curve:
        with args.training_curve.open(encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        train = [(float(row["step"]), float(row["loss"])) for row in history if row.get("loss")]
        validation = [
            (float(row["step"]), float(row["eval_loss"]))
            for row in history
            if row.get("eval_loss")
        ]
        figure, axis = plt.subplots(figsize=(7, 4))
        if train:
            axis.plot(*zip(*train), label="training loss")
        if validation:
            axis.plot(*zip(*validation), marker="o", label="validation loss")
        axis.set(xlabel="optimizer step", ylabel="loss", title="Run 2 learning curve")
        axis.legend()
        figure.tight_layout()
        figure.savefig(args.output_directory / "training_curve.png", dpi=180)
        plt.close(figure)

    summaries = [(label, json.loads(Path(path).read_text(encoding="utf-8"))) for label, path in args.summary]
    difficulties = ["easy", "medium", "hard", "extra"]
    width = 0.8 / len(summaries)
    figure, axis = plt.subplots(figsize=(8, 4))
    for model_index, (label, summary) in enumerate(summaries):
        values = [summary.get("by_difficulty", {}).get(level, {}).get("accuracy", 0) for level in difficulties]
        positions = [index - 0.4 + width / 2 + model_index * width for index in range(4)]
        axis.bar(positions, values, width=width, label=label)
    axis.set_xticks(range(4), difficulties)
    axis.set_ylim(0, 1)
    axis.set(ylabel="execution accuracy", title="Accuracy by Spider difficulty")
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output_directory / "accuracy_by_difficulty.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()

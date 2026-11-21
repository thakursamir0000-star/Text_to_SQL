from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    question: str
    query: str
    db_id: str
    difficulty: str | None = None


def load_spider_json(path: str | Path) -> list[Example]:
    """Load Spider's train/dev JSON while preserving optional difficulty labels."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Example(
            question=row["question"],
            query=row["query"],
            db_id=row["db_id"],
            difficulty=row.get("difficulty"),
        )
        for row in raw
    ]


def split_train_validation(
    examples: Iterable[Example], validation_fraction: float = 0.05, seed: int = 42
) -> tuple[list[Example], list[Example], set[str]]:
    """Split by database, preventing schema leakage between train and validation."""
    items = list(examples)
    db_ids = sorted({x.db_id for x in items})
    if len(db_ids) < 2:
        raise ValueError("At least two databases are required for a database-level split")
    rng = random.Random(seed)
    rng.shuffle(db_ids)
    n_validation = max(1, round(len(db_ids) * validation_fraction))
    validation_ids = set(db_ids[:n_validation])
    train = [x for x in items if x.db_id not in validation_ids]
    validation = [x for x in items if x.db_id in validation_ids]
    return train, validation, validation_ids


def write_jsonl(examples: Iterable[Example], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Example]:
    with Path(path).open(encoding="utf-8") as handle:
        return [Example(**json.loads(line)) for line in handle if line.strip()]

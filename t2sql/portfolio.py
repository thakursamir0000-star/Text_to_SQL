from __future__ import annotations

import hashlib
import random

from t2sql.data import Example


def example_id(example: Example) -> str:
    """Return a stable identifier for one normalized text-to-SQL example."""
    payload = f"{example.db_id}\0{example.question}\0{example.query}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def select_database_stratified(
    examples: list[Example], count: int, seed: int
) -> tuple[list[Example], list[int]]:
    """Select deterministically while spreading examples across databases."""
    if count > len(examples):
        raise ValueError(f"Requested {count} examples from a split containing {len(examples)}")
    rng = random.Random(seed)
    by_database: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        by_database.setdefault(example.db_id, []).append(index)
    database_ids = sorted(by_database)
    rng.shuffle(database_ids)
    for indices in by_database.values():
        rng.shuffle(indices)
    chosen: list[int] = []
    while len(chosen) < count:
        made_progress = False
        for db_id in database_ids:
            if by_database[db_id] and len(chosen) < count:
                chosen.append(by_database[db_id].pop())
                made_progress = True
        if not made_progress:
            break
    chosen.sort()
    return [examples[index] for index in chosen], chosen

from __future__ import annotations

import hashlib

from t2sql.data import Example


def example_id(example: Example) -> str:
    """Return a stable identifier for one normalized text-to-SQL example."""
    payload = f"{example.db_id}\0{example.question}\0{example.query}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]

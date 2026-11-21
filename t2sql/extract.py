from __future__ import annotations

import re

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql(reply: str) -> str:
    """Apply one shared, deliberately small SQL extraction rule to all models."""
    text = reply.strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    text = re.sub(r"^\s*(?:SQL\s*:\s*)", "", text, flags=re.IGNORECASE)
    match = re.search(r"\b(?:SELECT|WITH)\b", text, re.IGNORECASE)
    if match:
        text = text[match.start() :]
    semicolon = text.find(";")
    if semicolon >= 0:
        text = text[: semicolon + 1]
    return text.strip()

from __future__ import annotations

import re

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_START = re.compile(r"\b(?:SELECT|WITH)\b", re.IGNORECASE)


def extract_sql(reply: str) -> str:
    """Apply one shared, deliberately small SQL extraction rule to all models."""
    text = reply.replace("<|im_end|>", "").strip()
    if not text:
        return ""
    fenced_blocks = _FENCE.findall(text)
    if fenced_blocks:
        text = next((block for block in fenced_blocks if _START.search(block)), fenced_blocks[0])
        text = text.strip()
    text = re.sub(r"^\s*(?:SQL\s*:\s*)", "", text, flags=re.IGNORECASE)
    match = _START.search(text)
    if match:
        text = text[match.start() :]
    else:
        return ""
    semicolon = text.find(";")
    if semicolon >= 0:
        text = text[: semicolon + 1]
    return text.strip()

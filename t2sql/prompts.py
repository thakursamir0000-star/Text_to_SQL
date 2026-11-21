from __future__ import annotations

PROMPT_TEMPLATE = """You are given a SQLite database schema and a question.
Return only one read-only SQL query that answers the question.

Schema:
{schema}

Question: {question}
SQL:"""


def make_prompt(schema: str, question: str) -> str:
    return PROMPT_TEMPLATE.format(schema=schema.strip(), question=question.strip())

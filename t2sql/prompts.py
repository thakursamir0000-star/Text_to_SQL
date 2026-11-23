from __future__ import annotations

SYSTEM_PROMPT = (
    "You translate natural-language questions into SQLite. "
    "Return exactly one read-only SQL query and no explanation."
)

USER_TEMPLATE = """Schema:
{schema}

Question: {question}"""


def build_messages(
    schema: str, question: str, answer: str | None = None
) -> list[dict[str, str]]:
    """Build the one canonical chat conversation used by every v2 path."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                schema=schema.strip(), question=question.strip()
            ),
        },
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer.strip()})
    return messages


def render_inference_prefix(tokenizer, schema: str, question: str) -> str:
    return tokenizer.apply_chat_template(
        build_messages(schema, question), tokenize=False, add_generation_prompt=True
    )


def render_training_text(
    tokenizer, schema: str, question: str, answer: str
) -> tuple[str, str]:
    """Return the inference prefix and full training text, asserting identity."""
    prefix = render_inference_prefix(tokenizer, schema, question)
    full = tokenizer.apply_chat_template(
        build_messages(schema, question, answer),
        tokenize=False,
        add_generation_prompt=False,
    )
    if not full.startswith(prefix):
        raise ValueError("Training text does not start with the inference prefix")
    return prefix, full


def make_prompt(schema: str, question: str) -> str:
    """Backward-compatible plain prompt for older saved run-1 commands."""
    return "\n\n".join(message["content"] for message in build_messages(schema, question))

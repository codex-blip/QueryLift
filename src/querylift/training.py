"""What the fine-tuning learns from: one question with its gold SQL as tokens, with the prompt masked out of the loss."""
from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence

IGNORED = -100  # PyTorch's cross-entropy leaves out positions with this label
_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`)""")


def clean_sql(sql: str) -> str:
    """The gold SQL in the form that we want to read: one line, single spaces, no final semicolon, starts with SELECT.

    Text in quotes stays as it is.
    """
    parts = _QUOTED.split(sql.strip().rstrip("; \t\r\n"))
    sql = "".join(part if i % 2 else re.sub(r"\s+", " ", part) for i, part in enumerate(parts))
    return re.sub(r"^select\b", "SELECT", sql, flags=re.IGNORECASE)


def encode_example(tokenizer, prompt: str, sql: str, answer_start: str = "SELECT") -> tuple[list[int], list[int]]:
    """(tokens, labels). The labels are IGNORED for everything that the model gets for free: prompt and answer start.

    Prompt and answer are cut into tokens separately, exactly as when the model answers.
    """
    if not sql.startswith(answer_start):
        raise ValueError(f"the answer must begin with {answer_start}: {sql}")
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    given = tokenizer(text + answer_start).input_ids
    answer = [*tokenizer(sql[len(answer_start):]).input_ids, tokenizer.eos_token_id]
    return given + answer, [IGNORED] * len(given) + answer


def visit_order(n_examples: int, n_visits: int, seed: int) -> list[int]:
    """Which example comes when: every epoch goes through all examples once, in a new random order."""
    rng, order = random.Random(seed), []
    while len(order) < n_visits:
        order += rng.sample(range(n_examples), n_examples)
    return order[:n_visits]


def learning_rate(step: int, n_steps: int, highest: float, warmup: float = 0.03) -> float:
    """Rises in a line during the first `warmup` share of the steps, then falls along a cosine to 0. Steps from 0."""
    rising = max(1, round(warmup * n_steps))
    if step < rising:
        return highest * (step + 1) / rising
    return highest * 0.5 * (1 + math.cos(math.pi * (step - rising) / max(1, n_steps - rising)))


def subset(ids: Sequence[str], size: int, seed: int = 0) -> list[str]:
    """`size` random examples. A smaller subset is always part of a larger one, so that only the amount changes."""
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    return order[:size]

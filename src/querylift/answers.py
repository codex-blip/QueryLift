"""Get the SQL out of what the model wrote."""
from __future__ import annotations

import re

FENCE = "```"
# Quoted text and names (also if they are never closed), comments, or the semicolon we are looking for.
_PIECE = re.compile(
    r"""'(?:[^']|'')*(?:'|\Z)|"(?:[^"]|"")*(?:"|\Z)|`(?:[^`]|``)*(?:`|\Z)|\[[^\]]*(?:\]|\Z)|--[^\n]*|/\*.*?(?:\*/|\Z)|;""",
    re.DOTALL,
)
_FENCE_START = re.compile(r"```[ \t]*(?:(?!(?:select|with)\b)[^\s`]+)?", re.IGNORECASE)  # with its language name, if any
_FIRST_WORD = re.compile(r"\b(?:select|with)\b", re.IGNORECASE)


def sql_end(text: str) -> int | None:
    """Where the first statement ends: a semicolon outside quotes, or a code fence. None if it may go on."""
    fence = text.find(FENCE)
    for piece in _PIECE.finditer(text if fence < 0 else text[:fence]):
        if piece.group() == ";":
            return piece.start()
    return fence if fence >= 0 else None


def _from_sql_start(text: str) -> str:
    if re.match(r"\s*select\b", text, re.IGNORECASE):  # a fence that comes later closes the SQL
        return text
    if fence := _FENCE_START.search(text):
        return text[fence.end():]
    word = _FIRST_WORD.search(text)
    return text[word.start():] if word else text


def extract_sql(text: str) -> str | None:
    """The first SQL statement in the model's whole answer, without its semicolon."""
    text = _from_sql_start(text)
    return text[:sql_end(text)].strip() or None


def is_finished(text: str) -> bool:
    """Whether the first SQL statement is complete, so that the model can stop writing."""
    return sql_end(_from_sql_start(text)) is not None

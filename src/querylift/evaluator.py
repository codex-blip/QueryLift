"""Execution accuracy: does the prediction return the same result as the gold query?

The rules, and how they differ from the official Spider script, are in tests/SPEC.md and REPORT.md.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .executor import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, execute

Row = tuple

_TOKEN = re.compile(
    r"""
      (?P<skip> \s+ | --[^\n]* | /\*.*?(?:\*/|\Z)
              | '(?:[^']|'')*' | "(?:[^"]|"")*" | `(?:[^`]|``)*` | \[[^\]]*\] )
    | (?P<word> [^\W\d][\w$]* )
    | (?P<other> . )
    """,
    re.VERBOSE | re.DOTALL,
)
_BLANK = re.compile(r"\s|--|/\*")


class GoldQueryError(RuntimeError):
    """The gold query failed, so nothing can be scored against it."""


@dataclass(frozen=True)
class Comparison:
    equal: bool
    reason: str


@dataclass(frozen=True)
class Score:
    correct: bool
    reason: str
    pred_status: str
    pred_error: str | None
    gold_empty: bool
    ordered: bool
    exec_ms: float


def sql_words(sql: str) -> list[tuple[str, int]]:
    """(lower-case token, position) for everything outside strings, quoted names and comments.

    A quoted string or name appears as an empty token, so that it still separates its neighbours.
    """
    words = []
    for m in _TOKEN.finditer(sql):
        if m.lastgroup != "skip":
            words.append((m.group().lower(), m.start()))
        elif not _BLANK.match(m.group()):
            words.append(("", m.start()))
    return words


def has_top_level_order_by(sql: str) -> bool:
    depth = 0
    previous = ""
    for word, _ in sql_words(sql):
        if word == "(":
            depth += 1
        elif word == ")":
            depth -= 1
        elif depth == 0 and previous == "order" and word == "by":
            return True
        previous = word
    return False


def _canonical(value):
    """Absorb float noise. Whole floats that are exact stay as they are, so 1.0 still equals 1."""
    if isinstance(value, float) and not (value.is_integer() and abs(value) < 2**53):
        return float(f"{value:.12g}")
    return value


def _same_up_to_columns(gold: Sequence[Row], pred: Sequence[Row]) -> bool:
    """Is there ONE column permutation that makes the two multisets of rows equal?

    Trying all n! permutations is hopeless for wide results. First, colour refinement: a column is
    described by its values, a row by its (value, column colour) pairs, a column again by its
    (value, row colour) pairs, and so on until nothing changes. The descriptions ignore order, so
    matching columns must get equal colours. Then a search assigns columns of equal colour one at a
    time, and drops an assignment as soon as the rows cut down to the assigned columns differ.
    """
    if len(gold) != len(pred):
        return False
    sides = [list(zip(*gold)), list(zip(*pred))]  # columns of each side
    n = len(sides[0])

    names: dict = {}
    colours = [[names.setdefault(frozenset(Counter(c).items()), len(names)) for c in cols] for cols in sides]
    while True:
        if Counter(colours[0]) != Counter(colours[1]):
            return False
        n_colours = len(names)
        rows = [
            [frozenset(Counter(zip(row, side_colours)).items()) for row in side_rows]
            for side_rows, side_colours in zip((gold, pred), colours)
        ]
        if Counter(rows[0]) != Counter(rows[1]):
            return False
        row_ids = {key: i for i, key in enumerate(set(rows[0]))}
        rows = [[row_ids[key] for key in side_rows] for side_rows in rows]
        names = {}
        colours = [
            [
                names.setdefault((old, frozenset(Counter(zip(column, side_rows)).items())), len(names))
                for old, column in zip(side_colours, cols)
            ]
            for side_colours, cols, side_rows in zip(colours, sides, rows)
        ]
        if len(names) == n_colours:
            break
    if Counter(colours[0]) != Counter(colours[1]):
        return False

    gold_cols, pred_cols = sides
    candidates = [[j for j in range(n) if colours[1][j] == colours[0][i]] for i in range(n)]
    order = sorted(range(n), key=lambda i: len(candidates[i]))
    first_seen: dict = {}
    twin = [first_seen.setdefault(c, j) for j, c in enumerate(pred_cols)]  # identical columns

    def extend(step: int, gold_groups: list[int], pred_groups: list[int], used: frozenset) -> bool:
        if step == n:
            return True
        i = order[step]
        gold_keys = list(zip(gold_groups, gold_cols[i]))
        target = Counter(gold_keys)
        ids = {key: k for k, key in enumerate(target)}
        tried = set()
        for j in candidates[i]:
            if j in used or twin[j] in tried:
                continue
            tried.add(twin[j])
            pred_keys = list(zip(pred_groups, pred_cols[j]))
            if Counter(pred_keys) == target and extend(
                step + 1, [ids[k] for k in gold_keys], [ids[k] for k in pred_keys], used | {j}
            ):
                return True
        return False

    return extend(0, [0] * len(gold), [0] * len(pred), frozenset())


def compare_results(
    gold_rows: Sequence[Row],
    pred_rows: Sequence[Row],
    n_gold_cols: int,
    n_pred_cols: int,
    ordered: bool,
) -> Comparison:
    if n_gold_cols != n_pred_cols:
        return Comparison(False, "column_count")

    gold = [tuple(map(_canonical, row)) for row in gold_rows]
    pred = [tuple(map(_canonical, row)) for row in pred_rows]
    if gold == pred or (not ordered and Counter(gold) == Counter(pred)):
        return Comparison(True, "match")

    # With row order fixed, some permutation works exactly when both sides have the same columns.
    if ordered and len(gold) == len(pred) and Counter(zip(*gold)) == Counter(zip(*pred)):
        return Comparison(True, "match_permuted")
    if Counter(gold) == Counter(pred) or _same_up_to_columns(gold, pred):
        return Comparison(False, "row_order") if ordered else Comparison(True, "match_permuted")
    # Two SETS of rows are equal exactly when the lists without repeats are equal as multisets.
    if _same_up_to_columns(list(set(gold)), list(set(pred))):
        return Comparison(False, "duplicates")
    return Comparison(False, "row_count" if len(gold) != len(pred) else "values")


def score_prediction(
    db_path: str | Path,
    gold_sql: str,
    pred_sql: str | None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> Score:
    gold = execute(db_path, gold_sql, timeout_s, max_rows)
    if gold.status != "ok" or gold.truncated:
        raise GoldQueryError(f"{gold.error or 'more rows than max_rows'} | {db_path} | {gold_sql}")

    ordered = has_top_level_order_by(gold_sql)
    pred = execute(db_path, pred_sql, timeout_s, max_rows)
    if pred.status != "ok":
        verdict = Comparison(False, pred.status)
    elif pred.truncated:
        verdict = Comparison(False, "row_count")
    else:
        verdict = compare_results(gold.rows, pred.rows, len(gold.columns), len(pred.columns), ordered)
    return Score(
        correct=verdict.equal,
        reason=verdict.reason,
        pred_status=pred.status,
        pred_error=pred.error,
        gold_empty=not gold.rows,
        ordered=ordered,
        exec_ms=pred.elapsed_ms,
    )

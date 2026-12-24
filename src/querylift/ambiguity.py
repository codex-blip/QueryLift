"""Find gold queries with more than one correct answer.

`SELECT name FROM ship ORDER BY built LIMIT 1` has two correct answers if two ships share the first
year, but the gold holds only one. We look for such queries by changing what SQL leaves open and
checking whether the answer changes:
1. ties in ORDER BY (the outermost one, and those with a LIMIT in subqueries) are broken in both directions;
2. the query runs on copies of the database without keys, whose rows are stored in another order. This
   also finds LIMIT without ORDER BY and columns that GROUP BY leaves undefined.
A difference proves that a query is ambiguous. No difference is strong evidence, not a proof.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .evaluator import compare_results, has_top_level_order_by, sql_words
from .executor import ExecResult, execute

# Fixed formulas instead of random(), so that every run gives the same copies.
ROW_ORDERS = ("rowid", "rowid DESC", "(rowid * 617) % 1009, rowid", "(rowid * 271) % 1009, rowid DESC")


def with_tie_breakers(sql: str, n_cols: int, direction: str) -> str:
    """Add the output columns, "ASC" or "DESC", to the outermost ORDER BY and to each inner ORDER BY ... LIMIT.

    For inner queries only the first column is added, because their number of columns is not known here.
    """
    points = []  # (position, number of columns to add)
    ordered = [False]  # one entry per open parenthesis: has this level an ORDER BY?
    end = len(sql)
    previous = ""
    for word, position in sql_words(sql):
        if word == "(":
            ordered.append(False)
        elif word == ")" and len(ordered) > 1:
            ordered.pop()
        elif word == "by" and previous == "order":
            ordered[-1] = True
        elif word == "limit" and ordered[-1]:
            points.append((position, n_cols if len(ordered) == 1 else 1))
            ordered[-1] = False
        elif word == ";":
            end = min(end, position)
        previous = word
    if ordered[0]:
        points.append((end, n_cols))
    for position, n in sorted(points, reverse=True):
        extra = "".join(f", {i} {direction}" for i in range(1, n + 1))
        sql = f"{sql[:position]}\n{extra} {sql[position:]}"  # the new line ends a trailing -- comment
    return sql


def reordered_copies(source: Path, folder: Path) -> list[Path]:
    """One copy of the database per entry of ROW_ORDERS, without keys or indexes."""
    copies = []
    for i, order in enumerate(ROW_ORDERS):
        target = Path(folder) / f"{Path(source).stem}_{i}.sqlite"
        conn = sqlite3.connect(target.resolve().as_uri(), uri=True, isolation_level=None)
        try:
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("ATTACH ? AS src", (f"{Path(source).resolve().as_uri()}?mode=ro&immutable=1",))
            objects = conn.execute("SELECT type, name, sql FROM src.sqlite_master ORDER BY type").fetchall()
            for kind, name, sql in objects:
                if kind == "table" and not name.startswith("sqlite_"):
                    quoted = '"' + name.replace('"', '""') + '"'
                    conn.execute(f"CREATE TABLE main.{quoted} AS SELECT * FROM src.{quoted} ORDER BY {order}")
                elif kind == "view":
                    conn.execute(sql)
        finally:
            conn.close()
        copies.append(target)
    return copies


def _same(a: ExecResult, b: ExecResult, ordered: bool) -> bool:
    verdict = compare_results(a.rows, b.rows, len(a.columns), len(b.columns), ordered)
    return verdict.reason == "match"  # a match that needs swapped columns is a different answer here


def is_ambiguous(db: Path, copies: list[Path], sql: str, timeout_s: float = 30.0) -> bool | None:
    """True if two correct answers were found, None if a run failed and no difference was seen."""
    ordered = has_top_level_order_by(sql)
    groups = [[execute(copy, sql, timeout_s) for copy in copies]]
    n_cols = len(groups[0][0].columns)
    up, down = (with_tie_breakers(sql, n_cols, d) for d in ("ASC", "DESC"))
    if up != sql:
        groups.append([execute(db, up, timeout_s), execute(db, down, timeout_s)])
    undecided = False
    for results in groups:
        usable = [r for r in results if r.status == "ok" and not r.truncated]
        undecided |= len(usable) < len(results)
        if any(not _same(usable[0], other, ordered) for other in usable[1:]):
            return True
    return None if undecided else False

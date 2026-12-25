"""Improve an answer without the gold query: tell the model what went wrong, repair aliases by rule, or vote on results.

Everything here sees only the question's database, the model's own SQL and what SQLite says about it.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope

from .errors import is_shared_key, tables_in_reach
from .evaluator import compare_results, has_top_level_order_by
from .executor import ExecResult, execute
from .schema import read_schema

TIMEOUT_S = 5.0  # for the model's own attempts; the final answer is scored with the usual limit
FEEDBACK = ("blind", "error", "hint")
TRIGGERS = ("invalid", "empty", "all")
SHOWN_ROWS = 3
_AGAIN = "Write a corrected SQLite query for the same question."


def is_empty(result: ExecResult) -> bool:
    """It ran, but found nothing: no rows, or only NULLs."""
    return result.status == "ok" and all(value is None for row in result.rows for value in row)


def needs_retry(trigger: str, result: ExecResult) -> bool:
    if trigger not in TRIGGERS:
        raise ValueError(f"unknown trigger {trigger!r}")
    return trigger == "all" or result.status != "ok" or (trigger == "empty" and is_empty(result))


def _table_without(sql: str, alias: str, name: str, columns: dict[str, set[str]]) -> str | None:
    """The table that `alias` stands for where the query reads `alias.name` but the table has no such column."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return None
    named_inside = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    for column in tree.find_all(exp.Column):
        if (column.table.lower(), column.name.lower()) == (alias, name):
            table = tables_in_reach(column).get(alias)
            if table in columns and table not in named_inside and name not in columns[table]:
                return table
    return None


def _hint(db_path: str | Path, sql: str, error: str) -> str:
    """What the schema says about the name that SQLite did not find."""
    tables = {t.name: [c.name for c in t.columns] for t in read_schema(db_path)}
    if error.startswith("no such table"):
        return f"The tables are: {', '.join(tables)}."
    if not (missing := re.match(r"no such column: (.+?)(?: - should this be.*)?$", error)):
        return ""
    alias, _, name = missing.group(1).replace('"', "").rpartition(".")
    owners = [t for t, columns in tables.items() if name.lower() in map(str.lower, columns)]
    lines = [f"The column {name} is in: {', '.join(owners)}." if owners else f"No table has a column {name}."]
    meant = _table_without(sql, alias.lower(), name.lower(), {t.lower(): set(map(str.lower, c)) for t, c in tables.items()})
    for table, columns in tables.items():
        if table.lower() == meant:
            what = f"{alias} is the table {table}, which" if alias.lower() != table.lower() else f"The table {table}"
            lines.append(f"{what} has the columns: {', '.join(columns)}.")
    return "\n".join(lines)


def _shown(result: ExecResult) -> str:
    rows = [" | ".join("NULL" if v is None else str(v)[:40] for v in row) for row in result.rows[:SHOWN_ROWS]]
    count = f"{len(result.rows)} row{'' if len(result.rows) == 1 else 's'}"
    return "\n".join([f"The query returns {count}:", " | ".join(result.columns), *rows])


def feedback(kind: str, db_path: str | Path, sql: str | None, result: ExecResult) -> str:
    """The message to the model after an attempt."""
    if kind not in FEEDBACK:
        raise ValueError(f"unknown feedback {kind!r}")
    if kind == "blind":
        return f"This query is wrong. {_AGAIN}"
    if result.status == "timeout":
        return f"The query takes too long. {_AGAIN}"
    if result.status != "ok":
        hint = _hint(db_path, sql or "", result.error or "") if kind == "hint" else ""
        return "\n".join(part for part in (f"SQLite says: {result.error}", hint, _AGAIN) if part)
    if is_empty(result):
        return f"The query runs, but it finds nothing. {_AGAIN}"
    return f"{_shown(result)}\nIf this answers the question, write the same query again. If not, write a corrected SQLite query."


def choose_attempt(results: Sequence[ExecResult]) -> int:
    """The last attempt that finds something, else the first that runs, else the last one."""
    found = [i for i, r in enumerate(results) if r.status == "ok" and not is_empty(r)]
    runs = [i for i, r in enumerate(results) if r.status == "ok"]
    return found[-1] if found else runs[0] if runs else len(results) - 1


def _hidden(column: exp.Column, outer: exp.Expression, alias: str) -> bool:
    """Whether a subquery between the column and `outer` uses the same alias for a table of its own."""
    select = column.find_ancestor(exp.Select)
    while select is not None and select is not outer:
        sources = (select.args.get("from_"), *select.args.get("joins", ()))
        if any(source and source.this.alias_or_name.lower() == alias.lower() for source in sources):
            return True
        select = select.find_ancestor(exp.Select)
    return False


def repair_aliases(sql: str, columns: dict[str, set[str]]) -> str | None:
    """Give a column the alias of the one table in its FROM clause that has it. None if nothing was changed.

    `columns`: the lower-case column names of every table. Join keys stay as they are: if b has no x,
    `ON a.x = b.x` would become `ON a.x = a.x`, which connects nothing.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        scopes = traverse_scope(tree)
    except SqlglotError:
        return None
    changed = False
    for scope in scopes:
        names = {alias: s.args["alias"].this if s.args.get("alias") else s.this for alias, s in scope.sources.items() if isinstance(s, exp.Table)}
        tables = {alias: s.name.lower() for alias, s in scope.sources.items() if isinstance(s, exp.Table)}
        for column in scope.columns:
            name, table = column.name.lower(), {a.lower(): t for a, t in tables.items()}.get(column.table.lower())
            if table not in columns or name in columns[table] or is_shared_key(column):  # a view is not in `columns`
                continue
            owners = [alias for alias, t in tables.items() if name in columns.get(t, ())]
            if len(owners) == 1 and not _hidden(column, scope.expression, owners[0]):
                column.set("table", names[owners[0]].copy())
                changed = True
    return tree.sql("sqlite") if changed else None


Results = dict[str | None, ExecResult]


def run_once(db_path: str | Path, sql: str | None, results: Results) -> ExecResult:
    """The result of a query. `results` remembers it, so that a slow query does not run again for every new answer."""
    if sql not in results:
        results[sql] = execute(db_path, sql, TIMEOUT_S)
    return results[sql]


def repair(db_path: str | Path, sql: str | None, results: Results | None = None) -> str | None:
    """The query with repaired aliases if it is invalid and the repaired one runs, else the query itself."""
    results = {} if results is None else results
    if not sql or run_once(db_path, sql, results).status != "error":
        return sql
    fixed = repair_aliases(sql, {t.name.lower(): {c.name.lower() for c in t.columns} for t in read_schema(db_path)})
    return fixed if fixed and run_once(db_path, fixed, results).status == "ok" else sql


def first_that_finds(db_path: str | Path, candidates: Sequence[str | None], results: Results | None = None) -> tuple[int, int]:
    """The first candidate that finds something, else the first that runs, else the first; and how many were needed.

    The cheap alternative to a vote: the next answer is only asked for if none so far finds anything.
    """
    results, runs = {} if results is None else results, None
    for i, sql in enumerate(candidates):
        result = run_once(db_path, sql, results)
        if result.status == "ok" and not is_empty(result):
            return i, i + 1
        if result.status == "ok" and runs is None:
            runs = i
    return runs or 0, len(candidates)


def _same(a: ExecResult, b: ExecResult, ordered: bool) -> bool:
    return compare_results(a.rows, b.rows, len(a.columns), len(b.columns), ordered).equal


def vote(
    db_path: str | Path, candidates: Sequence[str | None], found_first: bool = False, results: Results | None = None
) -> tuple[int, list[int]]:
    """The candidate whose result most candidates share, and the size of every group of equal results.

    Queries that do not run have no vote. The order of rows counts only between two queries that both end in ORDER BY.
    Equal numbers: the group that began first wins. Its first query is the answer. Without any running query: the first.
    `found_first`: queries that find nothing have a vote only if no query finds anything. Different mistakes often agree
    on an empty result.
    """
    results = {} if results is None else results
    groups: list[list[int]] = []
    for i, sql in enumerate(candidates):
        if not sql or run_once(db_path, sql, results).status != "ok" or results[sql].truncated:
            continue
        for group in groups:
            first = candidates[group[0]]
            if sql == first or _same(
                results[first], results[sql], has_top_level_order_by(first) and has_top_level_order_by(sql)
            ):
                group.append(i)
                break
        else:
            groups.append([i])
    if not groups:
        return 0, []
    if found_first:
        groups = [g for g in groups if not is_empty(results[candidates[g[0]]])] or groups
    return max(groups, key=lambda g: (len(g), -g[0]))[0], sorted(map(len, groups), reverse=True)


def decided(groups: Sequence[int], left: int, leading: ExecResult) -> bool:
    """Whether `left` more answers can no longer change the winner of a vote with `found_first`.

    `leading` is the result of the group that leads. If it is empty, a single answer that finds something still beats it.
    """
    first, second = [*groups, 0, 0][:2]
    return not is_empty(leading) and first - second > left

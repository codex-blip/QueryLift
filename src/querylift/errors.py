"""Sort failed predictions into categories with fixed rules, so that runs can be compared.

The rules see what went wrong, not why. The reasons come from reading the failures (see REPORT.md).
"""
from __future__ import annotations

import re
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .evaluator import compare_results, has_top_level_order_by
from .executor import execute
from .schema import read_schema

CATEGORIES = {
    "wrong alias": "invalid: the column belongs to another table at the same place of the query",
    "invented join key": "invalid: a.x = b.x, but only one of the two tables has x",
    "table not joined": "invalid: the column belongs to a table that is not joined at this place",
    "invented name": "invalid: a table that does not exist, or a column that no table has",
    "other invalid": "invalid: any other SQL error, or no SQL",
    "output columns": "right rows, but with extra or missing columns",
    "duplicates": "right rows, but some appear too often or not often enough",
    "row order": "right rows in the wrong order",
    "wrong tables": "wrong rows; other tables than in the gold query",
    "wrong values": "wrong rows; same tables, but each query has a text value that the other one lacks",
    "wrong logic": "wrong rows; same tables, any other difference",
}
MAX_COLUMNS = 12


@lru_cache(maxsize=None)
def _columns_by_table(db_path: str) -> dict[str, set[str]]:
    return {t.name.lower(): {c.name.lower() for c in t.columns} for t in read_schema(db_path)}


def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return None


def _tables(tree: exp.Expression) -> set[str]:
    named_inside = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    return {t.name.lower() for t in tree.find_all(exp.Table)} - named_inside


def _text_values(tree: exp.Expression, columns: set[str]) -> set[str]:
    """The text constants of a query. Spider also writes them in double quotes, like a column name."""
    found = {node.name for node in tree.find_all(exp.Literal) if node.is_string}
    found |= {node.name for node in tree.find_all(exp.Column) if isinstance(node.this, exp.Identifier) and node.this.quoted and node.name.lower() not in columns}
    return {value.strip("%") for value in found}


def tables_in_reach(column: exp.Column) -> dict[str, str]:
    """The tables that this column can belong to, as {alias: table}: those of its own SELECT and of the SELECTs around it."""
    found: dict[str, str] = {}
    select, hidden = column.find_ancestor(exp.Select), False
    while select:
        for source in (select.args.get("from_"), *select.args.get("joins", ())):
            if source and isinstance(source.this, exp.Table) and not hidden:
                found.setdefault(source.this.alias_or_name.lower(), source.this.name.lower())
        # A subquery in FROM or WITH does not see the tables next to it.
        hidden = not isinstance(select.find_ancestor(exp.From, exp.Join, exp.CTE, exp.Select), exp.Select)
        select = select.find_ancestor(exp.Select)
    return found


def is_shared_key(column: exp.Column) -> bool:
    """Whether the column is one side of a.x = b.x."""
    pair = column.parent
    return isinstance(pair, exp.EQ) and all(
        isinstance(side, exp.Column) and side.name.lower() == column.name.lower() for side in (pair.left, pair.right)
    )


def _invalid(db_path: str, sql: str, error: str) -> str:
    if error.startswith("no such table"):
        return "invented name"
    if not (missing := re.match(r"no such column: (.+?)(?: - should this be.*)?$", error)):
        return "other invalid"
    alias, _, name = missing.group(1).replace('"', "").lower().rpartition(".")
    columns = _columns_by_table(db_path)
    tree = _parse(sql)
    swapped = []  # places where another table in reach has the column
    for column in tree.find_all(exp.Column) if tree and alias else ():
        if (column.table.lower(), column.name.lower()) == (alias, name):
            tables = tables_in_reach(column)
            if name not in columns.get(tables.get(alias), ()) and any(name in columns.get(t, ()) for t in tables.values()):
                swapped.append(column)
    if swapped:
        return "invented join key" if any(map(is_shared_key, swapped)) else "wrong alias"
    return "table not joined" if any(name in names for names in columns.values()) else "invented name"


def _same_rows_other_columns(gold, pred, ordered: bool) -> bool:
    """Whether leaving out some columns of the wider result makes both equal."""
    n_gold, n_pred = len(gold.columns), len(pred.columns)
    wide, narrow = (gold, pred) if n_gold > n_pred else (pred, gold)
    if len(gold.rows) != len(pred.rows) or not gold.rows or len(wide.columns) > MAX_COLUMNS:
        return False
    n = len(narrow.columns)
    return any(
        compare_results(narrow.rows, [tuple(row[i] for i in keep) for row in wide.rows], n, n, ordered).equal
        for keep in combinations(range(len(wide.columns)), n)
    )


def categorise(db_path: str | Path, gold_sql: str, pred_sql: str | None, score: dict) -> str | None:
    """The category of one row of scores.jsonl. None if the prediction is correct."""
    db_path = str(db_path)
    if score["correct"]:
        return None
    if score["pred_status"] == "timeout":
        return "wrong logic"
    if score["pred_status"] != "ok":
        return _invalid(db_path, pred_sql or "", score["pred_error"] or "")
    if score["reason"] in ("duplicates", "row_order"):
        return score["reason"].replace("_", " ")
    if score["reason"] == "column_count":
        gold, pred = execute(db_path, gold_sql), execute(db_path, pred_sql)
        if _same_rows_other_columns(gold, pred, has_top_level_order_by(gold_sql)):
            return "output columns"
    gold_tree, pred_tree = _parse(gold_sql), _parse(pred_sql)
    if gold_tree is None or pred_tree is None:
        return "wrong logic"
    if _tables(gold_tree) != _tables(pred_tree):
        return "wrong tables"
    columns = set().union(*_columns_by_table(db_path).values())
    gold_values, pred_values = _text_values(gold_tree, columns), _text_values(pred_tree, columns)
    return "wrong values" if gold_values - pred_values and pred_values - gold_values else "wrong logic"

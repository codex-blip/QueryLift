"""Spider's difficulty label, ported from taoyds/test-suite-sql-eval evaluation.py (Apache-2.0).

The input is the parsed `sql` field that ships with Spider. The port keeps the original's quirks on
purpose (for example, `NOT` in WHERE and `AND` in HAVING count as aggregates), so that our labels match
published ones. tests/test_data.py checks it against the original on every training example.
"""
from __future__ import annotations

LEVELS = ("easy", "medium", "hard", "extra")
_LIKE = 9  # index of 'like' in Spider's list of WHERE operators


def _count_agg(units) -> int:
    return sum(unit[0] != 0 for unit in units)


def hardness(sql: dict) -> str:
    where, having, joins = sql["where"], sql["having"], sql["from"]["conds"]
    conditions = joins[::2] + where[::2] + having[::2]
    connectors = joins[1::2] + where[1::2] + having[1::2]

    clauses = sum(bool(sql[k]) for k in ("where", "groupBy", "orderBy")) + (sql["limit"] is not None)
    clauses += max(0, len(sql["from"]["table_units"]) - 1)
    clauses += connectors.count("or") + sum(c[1] == _LIKE for c in conditions)

    nested = sum(isinstance(c[i], dict) for c in conditions for i in (3, 4))
    nested += sum(sql[k] is not None for k in ("intersect", "except", "union"))

    aggregates = _count_agg(sql["select"][1]) + _count_agg(where[::2]) + _count_agg(sql["groupBy"])
    if sql["orderBy"]:
        units = sql["orderBy"][1]
        aggregates += _count_agg([u[1] for u in units if u[1]] + [u[2] for u in units if u[2]])
    aggregates += _count_agg(having)
    others = (aggregates > 1) + (len(sql["select"][1]) > 1) + (len(where) > 1) + (len(sql["groupBy"]) > 1)

    if clauses <= 1 and others == 0 and nested == 0:
        return "easy"
    if nested == 0 and ((others <= 2 and clauses <= 1) or (clauses <= 2 and others < 2)):
        return "medium"
    if (
        (others > 2 and clauses <= 2 and nested == 0)
        or (2 < clauses <= 3 and others <= 2 and nested == 0)
        or (clauses <= 1 and others == 0 and nested <= 1)
    ):
        return "hard"
    return "extra"

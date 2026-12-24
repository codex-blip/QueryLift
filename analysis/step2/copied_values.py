"""Does the model copy the example values of the prompt into its queries?

An answer counts if it compares a column with a constant that is one of the first three values of this very column,
and that is neither in the question nor in the gold query. `names` and `ddl` do not show any values, so their counts
say how often this happens by chance. The gold query is only used to count, never to answer.

python analysis/step2/copied_values.py val_ddl val_ddl_inline
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from querylift.data import ROOT, db_path, load_split
from querylift.runs import read_jsonl
from querylift.schema import example_values, read_schema

COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Between)


@lru_cache(maxsize=None)
def shown_values(db_id: str) -> set[tuple[str, str]]:
    """(column name, example value) for all columns of a database, in lower case."""
    path = db_path(db_id)
    return {(name.lower(), str(value).lower()) for table in read_schema(path)
            for name, values in example_values(path, table).items() for value in values}


def parse(sql: str | None) -> exp.Expression:
    try:
        return sqlglot.parse_one(sql or "", read="sqlite")
    except SqlglotError:
        return exp.Expression()


def compared_values(sql: str | None) -> set[tuple[str, str]]:
    """(column name, constant) for every comparison of a column with a constant, in lower case."""
    pairs = set()
    for comparison in parse(sql).find_all(*COMPARISONS):
        sides = list(comparison.iter_expressions())
        columns = [side.name.lower() for side in sides if isinstance(side, exp.Column)]
        pairs |= {(c, side.name.lower().strip("%")) for c in columns for side in sides if isinstance(side, exp.Literal)}
    return pairs


def copied(db_id: str, question: str, gold_sql: str, sql: str | None) -> list[tuple[str, str]]:
    # Spider also writes text in double quotes, which the parser reads as a column name.
    in_gold = {node.name.lower().strip("%") for node in parse(gold_sql).find_all(exp.Literal, exp.Column)}
    return sorted((column, value) for column, value in compared_values(sql) & shown_values(db_id) if value not in in_gold
                  and not re.search(rf"(?<!\d){re.escape(value)}(?!\d)", question.lower()))  # 5 is not in 2005


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="folder names inside runs/")
    parser.add_argument("--list", action="store_true", help="also print the constants")
    args = parser.parse_args()
    for name in args.runs:
        run = ROOT / "runs" / name
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        examples = {e.id: e for e in load_split(config["split"], config["sample"])}
        correct = {s["id"]: s["correct"] for s in read_jsonl(run / "scores.jsonl")}
        found = {}
        for p in read_jsonl(run / "predictions.jsonl"):
            e = examples[p["id"]]
            if pairs := copied(e.db_id, e.question, e.gold_sql, p["pred_sql"]):
                found[e.id] = pairs
        print(f"{name}: {len(found)} answers with a copied value, {sum(not correct[i] for i in found)} of them wrong")
        for i, pairs in found.items() if args.list else ():
            print(f"  {i} {'right' if correct[i] else 'wrong'}: {pairs} | {examples[i].question}")

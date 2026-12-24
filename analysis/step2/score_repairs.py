"""How many invalid queries would be right if their names were valid? Score the repairs that the readers made by hand.

repairs.jsonl has every invalid answer of val_ddl_inline with the smallest change that makes its names valid. Where a
column's table was missing, this change adds a join. Other mistakes were left in. The readers knew the gold query, so
this shows what is possible, not what the model will manage with an error message.

python analysis/step2/score_repairs.py
"""
from __future__ import annotations

from collections import Counter

import sqlglot
from sqlglot import exp

from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.runs import read_jsonl


def tables(sql: str) -> Counter:
    return Counter(t.name.lower() for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table))


def shape(sql: str) -> str:
    """The query with every name replaced by x."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    for name in tree.find_all(exp.Identifier):
        name.replace(exp.to_identifier("x"))
    return tree.sql("sqlite")


if __name__ == "__main__":
    folder, run = ROOT / "analysis" / "step2", ROOT / "runs" / "val_ddl_inline"
    examples = {e.id: e for e in load_split("val")}
    causes = {r["id"]: r["cause"] for r in read_jsonl(folder / "labels.jsonl")}
    before = {p["id"]: p["pred_sql"] for p in read_jsonl(run / "predictions.jsonl")}
    invalid = {s["id"] for s in read_jsonl(run / "scores.jsonl") if s["pred_status"] == "error"}
    repairs = {r["id"]: r["sql"] for r in read_jsonl(folder / "repairs.jsonl")}
    if repairs.keys() != invalid:
        raise SystemExit(f"missing: {sorted(invalid - repairs.keys())}, not invalid: {sorted(repairs.keys() - invalid)}")
    right, total = Counter(), Counter()
    for i, sql in repairs.items():
        score = score_prediction(db_path(examples[i].db_id), examples[i].gold_sql, sql)
        if score.pred_status != "ok":
            print(f"{i} still does not run: {score.pred_error}")
        if tables(sql) != tables(before[i]):
            change = "tables added, swapped or removed"
        else:
            change = "only column names or aliases changed" if shape(sql) == shape(before[i]) else "other parts changed"
        for group in ("all", change, causes[i]):
            total[group] += 1
            right[group] += score.correct
    for group, n in total.most_common():
        print(f"{group}: {right[group]} of {n} right after the repair, {100 * right[group] / len(examples):.1f} points of accuracy")

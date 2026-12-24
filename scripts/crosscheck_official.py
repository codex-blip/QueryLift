"""Compare our verdicts with the official Spider execution check on many (gold, prediction) pairs.

Predictions are other gold queries of the same database and edited copies of the gold query, so nothing
here comes from a model. Any disagreement except the one we expect exits with 1.

The official code cannot interrupt a query and tries up to n**n column permutations, so one wide pair
can run for hours. We therefore run the queries with our executor (each with a time limit), give the
rows to the official `result_eq`, and skip results wider than MAX_COLUMNS. Skips are reported.
"""
from __future__ import annotations

import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "test_suite_sql_eval"))
import exec_eval as official  # noqa: E402

from querylift.data import db_path, load_split  # noqa: E402
from querylift.evaluator import score_prediction  # noqa: E402
from querylift.executor import execute  # noqa: E402

MAX_DB_BYTES = 5_000_000  # a repeatable way to leave out slow queries, unlike measured time
MAX_COLUMNS = 6
EXPECTED = "both empty, different column counts"
PRED_TIMEOUT_S = 2.0


def edits(sql: str) -> dict[str, str]:
    out = {}

    def edit(name, change):
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
            if change(tree) is not False:
                out[name] = tree.sql(dialect="sqlite")
        except (sqlglot.errors.SqlglotError, AttributeError, IndexError):
            pass

    def flip_order(t):
        order = t.args.get("order")
        if order is None:
            return False
        for o in order.expressions:
            o.set("desc", not o.args.get("desc"))

    def swap_columns(t):
        if not isinstance(t, exp.Select) or len(t.expressions) < 2:
            return False
        t.set("expressions", t.expressions[1:] + t.expressions[:1])

    def toggle_distinct(t):
        if not isinstance(t, exp.Select):
            return False
        t.set("distinct", None if t.args.get("distinct") else exp.Distinct())

    def drop(key):
        return lambda t: False if t.args.get(key) is None else t.set(key, None) and None

    edit("reformatted", lambda t: None)
    edit("order flipped", flip_order)
    edit("columns rotated", swap_columns)
    edit("DISTINCT toggled", toggle_distinct)
    for key in ("order", "limit", "where"):
        edit(f"{key} dropped", drop(key))
    return out


def explain(db, gold_sql, pred_sql) -> str:
    """Only one intended difference occurs in this data. tests/test_official.py covers the others."""
    gold, pred = execute(db, gold_sql), execute(db, pred_sql)
    if gold.status == pred.status == "ok" and not gold.rows and not pred.rows and len(gold.columns) != len(pred.columns):
        return EXPECTED
    return "UNEXPLAINED"


def official_verdict(db, gold_sql: str, pred_sql: str, keep_distinct: bool) -> bool | None:
    """The steps of the official eval_exec_match, or None if the pair is too costly for it."""
    gold_sql, pred_sql = official.postprocess(gold_sql), official.postprocess(pred_sql)
    if not keep_distinct:
        gold_sql, pred_sql = official.remove_distinct(gold_sql), official.remove_distinct(pred_sql)
    gold, pred = (execute(db, q, PRED_TIMEOUT_S) for q in (gold_sql, pred_sql))
    if "timeout" in (gold.status, pred.status) or gold.truncated or pred.truncated:
        return None
    if gold.status != "ok":
        raise RuntimeError(f"gold failed: {gold.error} | {gold_sql}")
    if pred.status != "ok":
        return False
    if len(gold.columns) == len(pred.columns) > MAX_COLUMNS:
        return None
    return official.result_eq(gold.rows, pred.rows, order_matters="order by" in gold_sql.lower())


def compare(job) -> dict:
    db_id, gold_sql, kind, pred_sql = job
    db = db_path(db_id)
    result = {"kind": kind, "db": db_id, "gold": gold_sql, "pred": pred_sql, "why": None}
    strict = default = official_verdict(db, gold_sql, pred_sql, True)
    if "distinct" in f"{gold_sql} {pred_sql}".lower():  # otherwise both settings run the same queries
        default = official_verdict(db, gold_sql, pred_sql, False)
    if strict is None or default is None:
        return {**result, "skipped": True}
    ours = score_prediction(db, gold_sql, pred_sql)
    if strict != ours.correct:
        result["why"] = explain(db, gold_sql, pred_sql)
    return {**result, "skipped": False, "ours": ours.correct, "status": ours.pred_status, "strict": strict, "default": default}


def main() -> None:
    rng = random.Random(0)
    by_db = defaultdict(list)
    for e in sorted(load_split("train") + load_split("val"), key=lambda e: e.id):
        if db_path(e.db_id).stat().st_size <= MAX_DB_BYTES and e.gold_sql not in by_db[e.db_id]:
            by_db[e.db_id].append(e.gold_sql)
    jobs = []
    for db_id, queries in by_db.items():
        for sql in queries:
            jobs += [(db_id, sql, "other gold query", q) for q in rng.sample(queries, min(3, len(queries))) if q != sql]
            jobs += [(db_id, sql, kind, q) for kind, q in edits(sql).items()]
    with ProcessPoolExecutor(12) as pool:
        results = list(pool.map(compare, jobs, chunksize=64))

    done = [r for r in results if not r["skipped"]]
    print(f"{len(done)} pairs on {len(by_db)} databases ({len(results) - len(done)} skipped: too slow or too wide)")
    for kind in sorted({r["kind"] for r in done}):
        rs = [r for r in done if r["kind"] == kind]
        print(f"  {kind:18s} n={len(rs):5d}  ours correct={sum(r['ours'] for r in rs):5d}  "
              f"official correct={sum(r['strict'] for r in rs):5d}  did not run={sum(r['status'] != 'ok' for r in rs)}")
    print("disagreements with the official check (DISTINCT kept):", dict(Counter(r["why"] for r in done if r["why"])))
    looser = [r for r in done if r["default"] and not r["ours"]]
    stricter = [r for r in done if r["ours"] and not r["default"]]
    print(f"official default (DISTINCT removed) accepts {len(looser)} pairs that we reject, rejects {len(stricter)} that we accept")
    unexplained = [r for r in done if r["why"] == "UNEXPLAINED"]
    for r in unexplained[:15]:
        print("!!", r["why"], "|", r["db"], "| GOLD", r["gold"], "| PRED", r["pred"])
    sys.exit(1 if unexplained else 0)


if __name__ == "__main__":
    main()

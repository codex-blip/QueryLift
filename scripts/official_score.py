"""Score finished runs with the rules of the official Spider script, to compare them with published numbers.

Two versions: the official default, which removes DISTINCT from both queries, and with DISTINCT kept. The queries run in our
executor (read-only, 30 s), and the official code compares the rows. Pairs with more than 6 columns are compared by our
own rules, because the official code tries every order of the columns.

python scripts/official_score.py val_ddl_inline val_rag_none_0_ft-r16_all-11936
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import crosscheck_official as check

from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.executor import execute
from querylift.runs import read_jsonl


def verdicts(job) -> tuple[bool, bool, bool]:
    db_id, gold_sql, pred_sql = job
    out = []
    for keep_distinct in (False, True):
        gold, pred = (check.official.postprocess(q or "SELECT") for q in (gold_sql, pred_sql))
        if not keep_distinct:
            gold, pred = check.official.remove_distinct(gold), check.official.remove_distinct(pred)
        g, p = execute(db_path(db_id), gold), execute(db_path(db_id), pred)
        if g.status != "ok":
            raise RuntimeError(f"gold failed: {g.error} | {gold}")
        if p.status != "ok":
            out.append(False)
        elif len(g.columns) == len(p.columns) > check.MAX_COLUMNS:
            out.append(score_prediction(db_path(db_id), gold, pred).correct)
        else:
            out.append(check.official.result_eq(g.rows, p.rows, order_matters="order by" in gold.lower()))
    return *out, score_prediction(db_path(db_id), gold_sql, pred_sql).correct


if __name__ == "__main__":
    print("| run | official default | DISTINCT kept | ours |\n|---|---|---|---|")
    with ProcessPoolExecutor(8) as pool:
        for run in sys.argv[1:]:
            config = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))
            answers = {p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")}
            jobs = [(e.db_id, e.gold_sql, answers[e.id]) for e in load_split(config["split"], config["sample"])]
            rows = list(pool.map(verdicts, jobs, chunksize=8))
            print(f"| {run} | " + " | ".join(f"{100 * sum(column) / len(rows):.1f}" for column in zip(*rows)) + " |", flush=True)

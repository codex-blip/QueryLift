"""Control for the vote: take the first candidate that runs (and finds something), without any majority.

python analysis/step4/first_that_runs.py train_600_vote_prompts9_t0.5_repair
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from querylift.correct import TIMEOUT_S, is_empty, repair
from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.executor import execute
from querylift.runs import read_jsonl
from querylift.stats import accuracy, difference


def first(job) -> tuple[bool, bool]:
    e, candidates, with_repair = job
    path = db_path(e.db_id)
    runs = found = None
    for sql in candidates:
        sql = repair(path, sql) if with_repair else sql
        result = execute(path, sql, TIMEOUT_S)
        if result.status == "ok":
            runs = runs or sql
            if not is_empty(result):
                found = sql
                break
    right = lambda sql: score_prediction(path, e.gold_sql, sql).correct
    a = right(runs or candidates[0])
    return a, a if (found or runs) == runs else right(found)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for run in sys.argv[1:]:
            config = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))
            answers = [{p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / v / "predictions.jsonl")} for v in config["voters"]]
            voted = read_jsonl(ROOT / "runs" / run / "scores.jsonl")
            questions = {e.id: e for e in load_split(config["split"], config["sample"])}
            out = list(pool.map(first, [(questions[s["id"]], [a[s["id"]] for a in answers], config["repair"]) for s in voted], chunksize=4))
            print(f"{run}: vote {accuracy(voted)}")
            for k, name in enumerate(("first that runs", "first that finds something")):
                rows = [{**s, "correct": o[k]} for s, o in zip(voted, out)]
                print(f"   {name}: {accuracy(rows)}; vote minus this: {difference(voted, rows)}", flush=True)

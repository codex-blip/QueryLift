"""Is a swapped alias really the only mistake? Repair just that, score again, and see how many answers become right.

This is an analysis, not a method: the baseline is not repaired.
python analysis/step2/alias_check.py val_ddl
"""
from __future__ import annotations

import argparse
import json

from querylift.correct import repair_aliases
from querylift.data import ROOT, db_path, load_split
from querylift.errors import categorise
from querylift.evaluator import score_prediction
from querylift.runs import read_jsonl
from querylift.schema import read_schema


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder name inside runs/")
    run = ROOT / "runs" / parser.parse_args().run
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    examples = {e.id: e for e in load_split(config["split"], config["sample"])}
    predictions = {p["id"]: p["pred_sql"] for p in read_jsonl(run / "predictions.jsonl")}
    swapped = runs_now = right = 0
    for s in read_jsonl(run / "scores.jsonl"):
        e = examples[s["id"]]
        path = db_path(e.db_id)
        if categorise(path, e.gold_sql, predictions[e.id], s) != "wrong alias":
            continue
        swapped += 1
        fixed = repair_aliases(predictions[e.id], {t.name.lower(): {c.name.lower() for c in t.columns} for t in read_schema(path)})
        score = score_prediction(path, e.gold_sql, fixed)
        runs_now += score.pred_status == "ok"
        right += score.correct
    print(f"{run.name}: {swapped} answers with a wrong alias, {runs_now} run after the repair, {right} of them are right")

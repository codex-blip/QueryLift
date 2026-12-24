"""Score answers whose result we can predict, to test the whole pipeline before any model exists.

gold: the gold SQL itself, which must reach 100%. The other two show how much accuracy is free.
"""
from __future__ import annotations

import shutil

from querylift.data import ROOT, load_split
from querylift.runs import evaluate_run, save_predictions

RUNS = {
    "sanity_gold": lambda e: e.gold_sql,
    "sanity_select_1": lambda e: "SELECT 1",
    "sanity_no_rows": lambda e: "SELECT NULL WHERE 0",
}

if __name__ == "__main__":
    for name, answer in RUNS.items():
        run_dir = ROOT / "runs" / name
        shutil.rmtree(run_dir, ignore_errors=True)  # these runs are generated, so they can be replaced
        predictions = [{"id": e.id, "pred_sql": answer(e), "gen_ms": None} for e in load_split("val")]
        save_predictions(run_dir, {"model": None, "answer": name}, predictions)
        s = evaluate_run(run_dir, "val")
        print(name, s["execution_accuracy"], "| gold not empty:", s["gold_not_empty"], "| invalid:",
              s["invalid_sql_percent"], "| exec:", s["execution_latency"], "|", s["reasons"])
    if evaluate_run(ROOT / "runs" / "sanity_gold", "val")["execution_accuracy"]["percent"] != 100:
        raise SystemExit("the gold SQL does not score 100%: the evaluator or the data is wrong")

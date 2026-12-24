"""How much of the gain from beginning the answer with SELECT is only noise?

Often the model begins with SELECT by itself. Then both runs have to continue exactly the same text, and any
difference comes from 16-bit rounding in batches of another shape. Only the other answers can show a real effect.

python analysis/step2/start_noise.py train_600_ddl train_600_ddl_free
"""
from __future__ import annotations

import argparse

from querylift.data import ROOT
from querylift.runs import read_jsonl
from querylift.stats import difference

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("given", help="run in which we begin every answer with SELECT")
    parser.add_argument("free", help="run in which the model begins by itself")
    args = parser.parse_args()
    given, free = ({s["id"]: s for s in read_jsonl(ROOT / "runs" / run / "scores.jsonl")} for run in (args.given, args.free))
    answers = {p["id"]: p["answer"] for p in read_jsonl(ROOT / "runs" / args.free / "predictions.jsonl")}
    same = [i for i in given if answers[i].startswith("SELECT")]
    other = [i for i in given if not answers[i].startswith("SELECT")]
    for name, ids in (("begin with SELECT anyway", same), ("begin with something else", other)):
        print(f"{len(ids)} answers {name}: {sum(given[i]['correct'] for i in ids)} right with the given start, "
              f"{sum(free[i]['correct'] for i in ids)} without")
    without_noise = [given[i] if i in set(same) else free[i] for i in given]
    print("difference:", difference(list(given.values()), list(free.values())))
    print("difference without the noise:", difference(list(given.values()), without_noise))

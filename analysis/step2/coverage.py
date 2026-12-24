"""How often do our 95% intervals contain the true value? A simulation.

The 20 databases of val, with the real scores of a run, play the whole world, so the true value is known. Each
simulated study draws 20 of them with replacement and computes the interval as stats.py does. For comparison we also
compute the plain bootstrap interval, which leaves out 2.5% of the draws at each end.

python analysis/step2/coverage.py        # about a minute, on 6 processor cores
"""
from __future__ import annotations

import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from querylift import stats
from querylift.data import ROOT
from querylift.runs import read_jsonl

STUDIES, DRAWS = 2000, 1000
PAIRS = [("val_ddl_inline", None), ("val_names", "val_ddl"), ("val_bare_ddl", "val_names"),
         ("val_ddl_inline", "val_ddl"), ("val_ddl_values", "val_ddl"), ("val_qwen", "val_ddl_inline")]


def simulate(pair: tuple[str, str | None]) -> str:
    run, reference = pair
    before = {s["id"]: s["correct"] for s in read_jsonl(ROOT / "runs" / reference / "scores.jsonl")} if reference else {}
    totals = defaultdict(lambda: (0, 0))
    for s in read_jsonl(ROOT / "runs" / run / "scores.jsonl"):
        gain, size = totals[s["db_id"]]
        totals[s["db_id"]] = (gain + s["correct"] - before.get(s["id"], 0), size + 1)
    world = [totals[db] for db in sorted(totals)]
    truth = 100 * sum(gain for gain, _ in world) / sum(size for _, size in world)
    cells = [f"{run} - {reference}" if reference else f"accuracy of {run}"]
    for tail in (lambda databases: 0.025, stats._tail):  # plain, ours
        stats._tail = tail
        rng, hits, width = random.Random(0), 0, 0.0  # the same studies for both
        for study in range(STUDIES):
            drawn = {str(i): db for i, db in enumerate(rng.choices(world, k=len(world)))}
            interval = stats._bootstrap(drawn, study, DRAWS)
            hits += interval.low <= truth <= interval.high
            width += interval.high - interval.low
        cells += [f"{100 * hits / STUDIES:.1f}%", f"{width / STUDIES:.1f}"]
    return f"| {' | '.join(cells)} |"


if __name__ == "__main__":
    print("| | plain interval contains the truth | mean width | our interval contains the truth | mean width |\n|---|---|---|---|---|")
    with ProcessPoolExecutor(6) as pool:
        print("\n".join(pool.map(simulate, PAIRS)))

"""What does each round of self-correction bring? Scores the saved attempts as if we had stopped earlier.

python analysis/step4/rounds.py train_600_ddl_inline_fix_repair_hint_3 [more runs]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from querylift.correct import TIMEOUT_S, choose_attempt
from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.executor import execute
from querylift.runs import read_jsonl


def right_after(job) -> list[bool]:
    """Whether the chosen answer is right after 0, 1, 2, … rounds."""
    e, attempts = job
    results = [execute(db_path(e.db_id), a["sql"], TIMEOUT_S) for a in attempts]
    score: dict = {}
    out = []
    for n in range(1, len(attempts) + 1):
        sql = attempts[choose_attempt(results[:n])]["sql"]
        if sql not in score:
            score[sql] = score_prediction(db_path(e.db_id), e.gold_sql, sql).correct
        out.append(score[sql])
    return out


if __name__ == "__main__":
    print("| run | round | asked | same query as before | right in total | accuracy |\n|---|---|---|---|---|---|")
    with ProcessPoolExecutor(6) as pool:
        for run in sys.argv[1:]:
            config = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))
            rows = {p["id"]: p["attempts"] for p in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")}
            questions = load_split(config["split"], config["sample"])
            right = list(pool.map(right_after, [(e, rows[e.id]) for e in questions], chunksize=8))
            for n in range(config["rounds"] + 1):
                asked = [a for a in rows.values() if len(a) > n] if n else []
                repeated = sum(a[n]["sql"] in [b["sql"] for b in a[:n]] for a in asked)
                total = sum(r[min(n, len(r) - 1)] for r in right)
                print(f"| {run} | {n} | {len(asked)} | {repeated} | {total} | {100 * total / len(right):.2f} |", flush=True)

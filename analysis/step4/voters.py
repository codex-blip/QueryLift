"""How many voters are needed? Accuracy for the first n voters, and how often we could stop asking early.

Early stop: ask one voter after another, and stop when the leading group can no longer be overtaken or tied. With
vote_found, a group of empty results never leads for sure, because one later answer that finds something beats it. The
answer is then the same as that of the full vote, so only the cost changes.

python analysis/step4/voters.py train_600_vote_t0.5_5_repair train_600_vote_prompts9_t0.5_repair
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from querylift.correct import is_empty, repair, run_once, vote
from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.runs import read_jsonl


def follow(job) -> tuple[list[bool], int, bool]:
    e, candidates, with_repair, found_first = job
    path = db_path(e.db_id)
    if with_repair:
        candidates = [repair(path, sql) for sql in candidates]
    score: dict = {}
    ran: dict = {}
    right, stop, stopped_sql = [], None, None
    for n in range(1, len(candidates) + 1):
        winner, groups = vote(path, candidates[:n], found_first, ran)
        sql = candidates[winner]
        if sql not in score:
            score[sql] = score_prediction(path, e.gold_sql, sql).correct
        right.append(score[sql])
        lead = (groups[0] if groups else 0) - (groups[1] if len(groups) > 1 else 0)
        sure = lead > len(candidates) - n and not (found_first and is_empty(run_once(path, sql, ran)))
        if stop is None and (sure or n == len(candidates)):
            stop, stopped_sql = n, sql
    return right, stop, score[stopped_sql]


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for run in sys.argv[1:]:
            config = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))
            answers = [{p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / v / "predictions.jsonl")} for v in config["voters"]]
            questions = load_split(config["split"], config["sample"])
            out = list(pool.map(follow, [(e, [a[e.id] for a in answers], config["repair"], config.get("pick") == "vote_found") for e in questions], chunksize=4))
            n = len(questions)
            print(f"{run}: accuracy with the first 1, 2, … voters: "
                  + ", ".join(f"{100 * sum(r[k] for r, *_ in out) / n:.1f}" for k in range(len(answers))))
            print(f"   early stop: {sum(s for _, s, _ in out) / n:.2f} answers per question instead of {len(answers)}, "
                  f"accuracy {100 * sum(c for *_, c in out) / n:.1f}", flush=True)

"""Combine the answers of several finished runs: the result that most of them share, or the first that finds something.

Needs no GPU. --pick first asks the next voter only if no answer so far finds anything, so it needs fewer answers. The first run named is the first candidate and wins ties. --repair repairs aliases by rule before the vote.

python scripts/vote.py --name val_vote_t0.5_8 val_ddl_inline val_ddl_inline_t0.5_s1 val_ddl_inline_t0.5_s2 …
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from querylift.correct import TIMEOUT_S, first_that_finds, repair, vote
from querylift.data import ROOT, db_path, load_split
from querylift.runs import evaluate_run, read_jsonl, save_predictions


def elect(job: tuple[str, list[str | None], bool, str]) -> tuple[list[str | None], int, dict]:
    db_id, candidates, with_repair, pick = job
    if with_repair:
        fixed = {sql: repair(db_path(db_id), sql) for sql in set(candidates)}
        candidates = [fixed[sql] for sql in candidates]
    if pick == "first":
        winner, asked = first_that_finds(db_path(db_id), candidates)
        return candidates, winner, {"asked": asked}
    winner, groups = vote(db_path(db_id), candidates, found_first=pick == "vote_found")
    return candidates, winner, {"asked": len(candidates), "groups": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--name", required=True, help="folder name of the new run")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--pick", choices=("vote", "vote_found", "first"), default="vote")
    args = parser.parse_args()
    configs = [json.loads((ROOT / "runs" / r / "config.json").read_text(encoding="utf-8")) for r in args.runs]
    if len({(c["split"], c["sample"]) for c in configs}) != 1:
        raise SystemExit("the runs must answer the same questions")
    if len({c.get("adapter") for c in configs}) != 1:
        raise SystemExit("the runs come from different models")
    split, sample = configs[0]["split"], configs[0]["sample"]
    answers = [{p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / r / "predictions.jsonl")} for r in args.runs]
    questions = load_split(split, sample)
    with ProcessPoolExecutor(6) as pool:
        elected = list(pool.map(elect, [(e.db_id, [a[e.id] for a in answers], args.repair, args.pick) for e in questions], chunksize=4))
    folder = ROOT / "runs" / args.name
    save_predictions(folder, {"split": split, "sample": sample, "voters": args.runs, "repair": args.repair, "pick": args.pick, "attempt_timeout_s": TIMEOUT_S,
                             **({"adapter": configs[0]["adapter"]} if configs[0].get("adapter") else {})}, [
        {"id": e.id, "pred_sql": candidates[winner], "gen_ms": None, "winner": winner, **more}
        for e, (candidates, winner, more) in zip(questions, elected)
    ])
    s = evaluate_run(folder, split, workers=6, sample=sample)
    print(f"{folder.name}: accuracy {s['execution_accuracy']['percent']}%, invalid {s['invalid_sql_percent']}%, "
          f"{sum(m['asked'] for *_, m in elected) / len(questions):.2f} answers per question", flush=True)


if __name__ == "__main__":
    main()

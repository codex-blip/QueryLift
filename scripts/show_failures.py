"""Write the failures of a run as readable text: question, both queries, both results.

python scripts/show_failures.py val_ddl --out failures.txt
python scripts/show_failures.py val_ddl --db swimming climbing --out part.txt
python scripts/show_failures.py val_ddl --random 50 --out second_reader.txt
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import groupby
from pathlib import Path

from querylift.data import ROOT, db_path, load_split
from querylift.executor import execute
from querylift.prompts import schema_text
from querylift.runs import read_jsonl

ROWS = 5


def show_result(path: Path, sql: str | None) -> str:
    result = execute(path, sql)
    if result.status != "ok":
        return f"{result.status}: {result.error}"
    rows = [str(row)[:300] for row in result.rows[:ROWS]]
    return f"{len(result.rows)} rows, columns {list(result.columns)}" + "".join(f"\n    {row}" for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder name inside runs/")
    parser.add_argument("--db", nargs="*", help="only these databases")
    parser.add_argument("--random", type=int, help="only this many random failures, the same ones every time")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = ROOT / "runs" / args.run
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    examples = {e.id: e for e in load_split(config["split"], config["sample"])}
    predictions = {p["id"]: p["pred_sql"] for p in read_jsonl(run / "predictions.jsonl")}
    failures = [s for s in read_jsonl(run / "scores.jsonl") if not s["correct"]]
    failures = [s for s in failures if not args.db or s["db_id"] in args.db]
    if args.random:
        failures = random.Random(0).sample(failures, args.random)
    failures.sort(key=lambda s: (s["db_id"], s["id"]))

    out = []
    for db_id, group in groupby(failures, key=lambda s: s["db_id"]):
        path = db_path(db_id)
        out.append(f"{'=' * 100}\nDATABASE {db_id}\n{schema_text('ddl_inline', path)}\n")
        for s in group:
            e = examples[s["id"]]
            flags = "".join(f" [{name}]" for name, on in (
                ("row order matters", s["ordered"]), ("gold is empty", e.gold_empty), ("gold has ties", e.order_ambiguous)
            ) if on)
            out.append(
                f"--- {e.id} ({e.hardness}) reason={s['reason']}{flags}\nQUESTION: {e.question}\n"
                f"GOLD: {e.gold_sql}\nPRED: {predictions[e.id]}\n"
                f"  gold result: {show_result(path, e.gold_sql)}\n  pred result: {show_result(path, predictions[e.id])}\n"
            )
    args.out.write_text("\n".join(out), encoding="utf-8")
    print(f"{len(failures)} failures written to {args.out}")

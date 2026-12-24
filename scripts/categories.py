"""Count the failures of each run by category, as a table: python scripts/categories.py val_ddl val_ddl_rows"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from querylift.data import ROOT, db_path, load_split
from querylift.errors import CATEGORIES, categorise
from querylift.runs import read_jsonl

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="folder names inside runs/")
    runs = parser.parse_args().runs
    counts = {}
    for name in runs:
        run = ROOT / "runs" / name
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        gold = {e.id: e.gold_sql for e in load_split(config["split"], config["sample"])}
        predictions = {p["id"]: p["pred_sql"] for p in read_jsonl(run / "predictions.jsonl")}
        counts[name] = Counter(
            categorise(db_path(s["db_id"]), gold[s["id"]], predictions[s["id"]], s)
            for s in read_jsonl(run / "scores.jsonl") if not s["correct"]
        )
    print(f"| category | {' | '.join(runs)} | meaning |")
    print("|---" * (len(runs) + 2) + "|")
    for category, meaning in CATEGORIES.items():
        print(f"| {category} | {' | '.join(str(counts[r][category]) for r in runs)} | {meaning} |")
    print(f"| **all failures** | {' | '.join(str(counts[r].total()) for r in runs)} | |")

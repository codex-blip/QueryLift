"""Compare finished runs on the same questions. The first one is the reference.

python scripts/compare.py val_ddl val_names val_ddl_rows
"""
from __future__ import annotations

import argparse
import json
from statistics import median

from querylift.data import ROOT
from querylift.runs import read_jsonl
from querylift.stats import accuracy, difference, share_of_wins

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="folder names inside runs/")
    names = parser.parse_args().runs
    all_scores = {name: read_jsonl(ROOT / "runs" / name / "scores.jsonl") for name in names}
    reference, wins = all_scores[names[0]], share_of_wins(all_scores)
    print(f"Accuracy in %, difference to {names[0]} in points, with 95% intervals over databases.\nBest in: share of 10,000 draws of other databases in which the run would win")
    print("| run | accuracy | difference | better / worse | invalid SQL | gold not empty | gold not ambiguous | prompt tokens | best in |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in names:
        run = ROOT / "runs" / name
        scores, summary = all_scores[name], json.loads((run / "summary.json").read_text(encoding="utf-8"))
        before = {s["id"]: s["correct"] for s in reference}
        gained = sum(s["correct"] and not before[s["id"]] for s in scores)
        lost = sum(before[s["id"]] and not s["correct"] for s in scores)
        d = difference(scores, reference)
        known = [p["prompt_tokens"] for p in read_jsonl(run / "predictions.jsonl") if "prompt_tokens" in p]
        tokens = median(known) if known else 0  # a vote has no prompt of its own
        print(f"| {name} | {accuracy(scores)} | {d.estimate:+.1f} [{d.low:+.1f}, {d.high:+.1f}] | {gained} / {lost} | "
              f"{summary['invalid_sql_percent']:.1f} | {summary['gold_not_empty']['percent']:.1f} | "
              f"{summary['gold_not_ambiguous']['percent']:.1f} | {tokens:.0f} | {wins[name]:.0f}% |")

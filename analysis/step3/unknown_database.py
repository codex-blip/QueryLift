"""Accuracy when the database is not given: it has to be found first, then the question is answered on it.

python analysis/step3/unknown_database.py val_ddl_inline tables_val hybrid_values bm25_plain

If the right database is found, the prompt is the same as with a given database, and so is the answer of the run.
Any other database counts as wrong. So this needs no new answers. (Example retrieval: a run with examples was made
with examples that the right database allows.)
"""
import json
import sys

from querylift.data import ROOT
from querylift.runs import read_jsonl
from querylift.stats import accuracy

run, tables, *methods = sys.argv[1:]
scores = read_jsonl(ROOT / "runs" / run / "scores.jsonl")
found = json.loads((ROOT / "data" / "retrieval" / f"{tables}.json").read_text(encoding="utf-8"))
print(f"{run}, database given: {accuracy(scores)}\n")
print("| search | right database | right database and right answer | accuracy where the database was found | where it was not (answered with the right database) |")
print("|---|---|---|---|---|")
for method in methods or found:
    hit = {i: r["databases"][0] for i, r in found[method].items()}
    first = [{**s, "correct": hit[s["id"]] == s["db_id"]} for s in scores]
    both = [{**s, "correct": s["correct"] and f["correct"]} for s, f in zip(scores, first)]
    parts = [[s["correct"] for s, f in zip(scores, first) if f["correct"] is side] for side in (True, False)]
    print(f"| {method} | {accuracy(first)} | {accuracy(both)} | " + " | ".join(f"{100 * sum(p) / len(p):.1f} ({len(p)})" for p in parts) + " |")

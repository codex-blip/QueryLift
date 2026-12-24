"""How much of a difference comes from one database? The difference of each run to the first one, all databases and without each.

python analysis/step3/without_database.py val_ddl_inline val_rag_embed_masked_3 [more runs]
Prints the full difference and the two databases whose removal changes it most.
"""
import sys

from querylift.data import ROOT
from querylift.runs import read_jsonl
from querylift.stats import difference

base, *runs = [(name, read_jsonl(ROOT / "runs" / name / "scores.jsonl")) for name in sys.argv[1:]]
for name, scores in runs:
    full = difference(scores, base[1])
    print(f"{name}: {full}")
    without = {
        db: difference(*([s for s in rows if s["db_id"] != db] for rows in (scores, base[1])), n=2000)
        for db in {s["db_id"] for s in scores}
    }
    for db in sorted(without, key=lambda d: -abs(without[d].estimate - full.estimate))[:2]:
        print(f"   without {db}: {difference(*([s for s in rows if s['db_id'] != db] for rows in (scores, base[1])))}")

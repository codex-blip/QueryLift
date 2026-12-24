"""Which of the baseline's failures did fine-tuning fix, by the cause that a reader gave them in step 2? And which failures are new?

python analysis/step5/fixed_causes.py val_rag_none_0_ft-r16_all-11936
"""
import sys
from collections import Counter

from querylift.data import ROOT
from querylift.runs import read_jsonl

run = sys.argv[1]
before = {r["id"]: r for r in read_jsonl(ROOT / "analysis" / "step2" / "labels.jsonl")}
after = {r["id"]: r for r in read_jsonl(ROOT / "analysis" / "step5" / "labels.jsonl")}
wrong = {s["id"] for s in read_jsonl(ROOT / "runs" / run / "scores.jsonl") if not s["correct"]}
if wrong != after.keys():
    raise SystemExit("the labels of step 5 belong to another run")
total, still = Counter(r["cause"] for r in before.values()), Counter(r["cause"] for i, r in before.items() if i in wrong)
now, new = Counter(r["cause"] for r in after.values()), Counter(r["cause"] for i, r in after.items() if i not in before)
print("| cause | baseline failures | fixed | failures of the fine-tuned model | of these, the baseline was right |\n|---|---|---|---|---|")
for cause in sorted(total.keys() | now.keys(), key=lambda c: -total[c]):
    fixed = f"{total[cause] - still[cause]} ({100 * (total[cause] - still[cause]) / total[cause]:.0f}%)" if total[cause] else ""
    print(f"| `{cause}` | {total[cause]} | {fixed} | {now[cause]} | {new[cause]} |")
print(f"| all | {len(before)} | {len(before) - sum(still.values())} | {len(after)} | {sum(new.values())} |")
print("faulty gold query:", sum(r["gold_faulty"] for r in before.values()), "of", len(before), "before,", sum(r["gold_faulty"] for r in after.values()), "of", len(after), "after")

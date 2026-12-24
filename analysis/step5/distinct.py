"""Does fine-tuning change how often the model removes repeats with DISTINCT? Compared with the gold queries.

python analysis/step5/distinct.py val_ddl_inline val_rag_none_0_ft-r16_all-11936
"""
import re
import sys

from querylift.data import ROOT, load_split
from querylift.runs import read_jsonl


def outer(sql: str | None) -> bool:
    """SELECT DISTINCT at the start. DISTINCT inside COUNT(...) or a subquery has another purpose."""
    return bool(re.match(r"\s*SELECT\s+DISTINCT\b", sql or "", re.IGNORECASE))


train, val = load_split("train"), load_split("val")
print(f"gold queries that start with SELECT DISTINCT: train {100 * sum(outer(e.gold_sql) for e in train) / len(train):.1f}%, "
      f"val {100 * sum(outer(e.gold_sql) for e in val) / len(val):.1f}%")
gold, db = {e.id: outer(e.gold_sql) for e in val}, {e.id: e.db_id for e in val}
print("| run | uses it | needed and used | needed, not used | used, gold does not |\n|---|---|---|---|---|")
for name in sys.argv[1:]:
    used = {p["id"]: outer(p["pred_sql"]) for p in read_jsonl(ROOT / "runs" / name / "predictions.jsonl")}
    count = lambda g, u: sum(gold[i] == g and used[i] == u for i in used)
    print(f"| {name} | {100 * sum(used.values()) / len(used):.1f}% | {count(True, True)} | {count(True, False)} | {count(False, True)} |")
    student = [i for i in used if db[i] == "student_1"]
    print(f"|   only student_1 ({len(student)}, gold uses it {sum(gold[i] for i in student)} times) | {sum(used[i] for i in student)} times | | | |")

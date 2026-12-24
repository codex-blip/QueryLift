"""What does showing only the best tables do? Prints all numbers about the runs with 3 and 5 tables.

python analysis/step3/tables_shown.py
"""
import json

from querylift.data import ROOT, db_path, load_split
from querylift.retrieval import used_tables
from querylift.runs import read_jsonl
from querylift.schema import read_schema
from querylift.stats import difference


def load(run: str) -> list[dict]:
    return read_jsonl(ROOT / "runs" / run / "scores.jsonl")


def invalid(scores: list[dict]) -> list[dict]:
    return [{**s, "correct": s["pred_status"] != "ok"} for s in scores]


both: dict[int, list] = {3: [[], []], 5: [[], []]}
print("| split | tables shown | group | questions | right with all tables | right with the best ones |\n|---|---|---|---|---|---|")
for split, sample, name in (("train", 600, "train_600"), ("val", None, "val")):
    questions = load_split(split, sample)
    found = json.loads((ROOT / "data" / "retrieval" / f"tables_{name}.json").read_text(encoding="utf-8"))["hybrid_values"]
    base = load(f"{name}_ddl_inline")
    for k in (3, 5):
        run = load(f"{name}_rag_none_0_tables{k}")
        both[k][0] += run
        both[k][1] += base
        groups: dict[str, set] = {"nothing to cut": set(), "cut, all gold tables kept": set(), "cut, a gold table lost": set()}
        for e in questions:
            kept = used_tables(e.gold_sql) <= set(found[e.id]["tables"][:k])
            groups["nothing to cut" if len(read_schema(db_path(e.db_id))) <= k else
                   "cut, all gold tables kept" if kept else "cut, a gold table lost"].add(e.id)
        for group, ids in groups.items():
            print(f"| {name} | {k} | {group} | {len(ids)} | " + " | ".join(
                str(sum(s["correct"] for s in rows if s["id"] in ids)) for rows in (base, run)) + " |")
        print(f"| {name} | {k} | accuracy {difference(run, base)}, invalid SQL {difference(invalid(run), invalid(base))} |||||")
for k, (run, base) in both.items():
    print(f"\nboth splits together, {k} tables: accuracy {difference(run, base)}, invalid SQL {difference(invalid(run), invalid(base))}")

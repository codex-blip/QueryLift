"""Do examples help where one of them has the structure of the gold query? (Known only from the gold query: analysis, not a method.)

python analysis/step3/matching.py          # val, 3 examples by masked embeddings; random examples on the same questions
"""
import json

from querylift.data import ROOT, load_split
from querylift.retrieval import skeleton
from querylift.runs import read_jsonl
from querylift.stats import accuracy, difference

runs = {n: read_jsonl(ROOT / "runs" / n / "scores.jsonl") for n in ("val_ddl_inline", "val_rag_random_3", "val_rag_embed_masked_3")}
ranked = json.loads((ROOT / "data" / "retrieval" / "examples_val.json").read_text(encoding="utf-8"))
structure = {e.id: skeleton(e.gold_sql) for split in ("train", "val") for e in load_split(split)}
match = {i: any(structure[i] == structure[j] for j in best[:3]) for i, best in ranked["embed_masked"].items()}
none, random, similar = runs
for title, chosen in (("match", True), ("no match", False)):
    for left_out in ("", "student_1"):
        part = {n: [s for s in rows if match[s["id"]] is chosen and s["db_id"] != left_out] for n, rows in runs.items()}
        print(f"\n{title}{f', without {left_out}' if left_out else ''}: {len(part[none])} questions")
        print("   " + ", ".join(f"{n} {accuracy(rows).estimate:.1f}" for n, rows in part.items()))
        for a, b in ((similar, none), (random, none), (similar, random)):
            print(f"   {a} - {b}: {difference(part[a], part[b])}")
right = {s["id"]: s["correct"] for s in runs[none]}
for side in (True, False):
    ids = [i for i in right if right[i] is side]
    hits = sum(any(structure[i] == structure[j] for j in ranked["draft"][i][:3]) for i in ids)
    print(f"\ndraft: match among 3 for {100 * hits / len(ids):.1f}% of the questions that the first answer got {'right' if side else 'wrong'}")

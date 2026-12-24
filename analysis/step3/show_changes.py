"""Write the questions that one run answers right and another wrong, with the examples that the prompt showed.

python analysis/step3/show_changes.py val_ddl_inline val_rag_embed_masked_3 worse.txt better.txt
"""
import json
import sys
from pathlib import Path

from querylift.data import ROOT, db_path, load_split
from querylift.errors import categorise
from querylift.prompts import schema_text
from querylift.runs import read_jsonl

base, rag, *files = sys.argv[1:]
config = json.loads((ROOT / "runs" / rag / "config.json").read_text(encoding="utf-8"))
name = config["split"] + (f"_{config['sample']}" if config["sample"] else "")
ranked = json.loads((ROOT / "data" / "retrieval" / f"examples_{name}.json").read_text(encoding="utf-8"))[config["examples"]]
solved = {e.id: e for e in load_split("train")}
load = lambda run, file: {r["id"]: r for r in read_jsonl(ROOT / "runs" / run / file)}
scores, sql = [load(r, "scores.jsonl") for r in (base, rag)], [load(r, "predictions.jsonl") for r in (base, rag)]
questions = sorted(load_split(config["split"], config["sample"]), key=lambda e: (e.db_id, e.id))
for file, right_before in zip(files, (True, False)):
    out, last = [], None
    changed = [e for e in questions if scores[0][e.id]["correct"] is right_before and scores[1][e.id]["correct"] is not right_before]
    for e in changed:
        if e.db_id != last:
            last = e.db_id
            out.append(f"{'=' * 80}\nDATABASE {e.db_id}\n{schema_text('ddl_inline', db_path(e.db_id))}\n")
        wrong = 1 if right_before else 0
        s = scores[wrong][e.id]
        out.append(f"--- {e.id}\nQUESTION: {e.question}\nGOLD: {e.gold_sql}\n"
                   f"WITHOUT EXAMPLES ({'right' if right_before else 'wrong'}): {sql[0][e.id]['pred_sql']}\n"
                   f"WITH EXAMPLES ({'wrong' if right_before else 'right'}): {sql[1][e.id]['pred_sql']}\n"
                   f"AUTOMATIC CATEGORY of the wrong one: {categorise(db_path(e.db_id), e.gold_sql, sql[wrong][e.id]['pred_sql'], s)}"
                   f"; error: {s['pred_error']}")
        out += [f"  shown example {n}: {solved[i].question} | {' '.join(solved[i].gold_sql.split())}"
                for n, i in enumerate(ranked[e.id][:config["k"]], 1)] + [""]
    Path(file).write_text("\n".join(out), encoding="utf-8")
    print(len(changed), "questions in", file)

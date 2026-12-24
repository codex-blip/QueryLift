"""Time per question, answered alone: without examples, with 3 examples, with 3 examples as chat turns.

The same 50 val questions as in scripts/latency.py; the three prompts take turns. The time covers tokenizing and
generation. Search is timed by scripts/retrieve_examples.py. Saved in runs/latency_val_rag.

python analysis/step3/latency.py           # about 5 min
python analysis/step3/latency.py --show
"""
import json
import sys
import time
from statistics import median

import numpy as np

from querylift.data import ROOT, db_path, load_split
from querylift.prompts import build_prompt, build_rag_prompt, build_turns, schema_text
from querylift.retrieval import used_tables
from querylift.runs import read_jsonl, write_json, write_jsonl

run = ROOT / "runs" / "latency_val_rag"
if "--show" not in sys.argv:
    if run.exists():
        raise SystemExit(f"{run} already exists")
    from querylift.model import Generator

    ranked = json.loads((ROOT / "data" / "retrieval" / "examples_val.json").read_text(encoding="utf-8"))["embed_masked"]
    solved = {e.id: e for e in load_split("train")}
    generator, rows = Generator(), []
    questions = load_split("val", 50)
    for n, e in enumerate([questions[0], *questions]):  # the first one only warms up
        path, best = db_path(e.db_id), [solved[i] for i in ranked[e.id][:3]]
        prompts = {
            "no examples": build_prompt("ddl_inline", path, e.question),
            "3 examples": build_rag_prompt("ddl_inline", path, e.question, [(b.question, b.gold_sql) for b in best]),
            "3 examples as turns": build_turns("ddl_inline", path, e.question, [
                (b.question, b.gold_sql, schema_text("ddl_inline", db_path(b.db_id), used_tables(b.gold_sql))) for b in best]),
        }
        for name, prompt in prompts.items():
            start = time.perf_counter()
            answer = generator.generate([prompt])[0]
            ms = round(1000 * (time.perf_counter() - start), 1)
            if n:
                rows.append({"prompt": name, "id": e.id, "ms": ms, "prompt_tokens": answer.prompt_tokens,
                             "new_tokens": answer.new_tokens, "answer": answer.text})
    run.mkdir()
    write_json(run / "config.json", {"split": "val", "sample": 50, "search": "embed_masked", "k": 3, **generator.settings()})
    write_jsonl(run / "answers.jsonl", rows)
rows = read_jsonl(run / "answers.jsonl")
print("| prompt | median | 95% below | mean | prompt tokens, median | written tokens, median |\n|---|---|---|---|---|---|")
for name in dict.fromkeys(r["prompt"] for r in rows):
    g = [r for r in rows if r["prompt"] == name]
    ms = [r["ms"] / 1000 for r in g]
    print(f"| {name} | {median(ms):.2f} s | {np.quantile(ms, .95):.2f} s | {np.mean(ms):.2f} s | "
          f"{median(r['prompt_tokens'] for r in g):.0f} | {median(r['new_tokens'] for r in g):.0f} |")

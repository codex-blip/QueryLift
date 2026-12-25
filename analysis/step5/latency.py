"""Seconds per question of every method of steps 2 to 5, one question at a time, as in the demo.

The same 50 val questions as in scripts/latency.py. For each question the model gives the 9 answers of the vote, one after
another, and a second answer if the first one fails. From these times follows the time of every method. The original model
answers half of the questions before and half after the fine-tuned one, so that a warming laptop slows both alike.
Counted: tokenizing, generation, running and comparing the queries. Not counted: the search for tables and examples
(some hundredths of a second, see step 3). Saved in runs/latency_methods.
Where a vote may stop is computed from the saved queries. The field `stop` in the saved file is older and wrong: it also stopped when
the first answers agreed on an empty result.

python analysis/step5/latency.py           # about 15 min
python analysis/step5/latency.py --show
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import median

import numpy as np

from querylift.answers import extract_sql
from querylift.correct import TIMEOUT_S, decided, feedback, first_that_finds, needs_retry, repair, vote
from querylift.data import ROOT, db_path, load_split
from querylift.executor import execute
from querylift.prompts import build_rag_prompt
from querylift.runs import read_jsonl, write_json, write_jsonl

ADAPTER = "r16_all/step_11936"
run = ROOT / "runs" / "latency_methods"


def seconds(work):
    start = time.perf_counter()
    result = work()
    return result, time.perf_counter() - start


def early_stop(path, candidates: list[str]) -> int:
    """How many answers the vote needs until it is decided."""
    results = {}
    for n in range(1, len(candidates) + 1):
        winner, groups = vote(path, candidates[:n], found_first=True, results=results)
        if groups and decided(groups, len(candidates) - n, results[candidates[winner]]):
            return n
    return len(candidates)


def block(job: tuple[str, int, int]) -> tuple[dict, list[dict]]:
    """Time one model on some of the questions."""
    from querylift.model import Generator

    model, first, last = job
    ranked = json.loads((ROOT / "data" / "retrieval" / "examples_val.json").read_text(encoding="utf-8"))
    tables = json.loads((ROOT / "data" / "retrieval" / "tables_val.json").read_text(encoding="utf-8"))["hybrid_values"]
    solved = {e.id: (e.question, e.gold_sql) for e in load_split("train")}
    part, rows = load_split("val", 50)[first:last], []
    generator = Generator(adapter=ROOT / "adapters" / ADAPTER if model == "fine-tuned" else None)

    def ask(text, seed=0):
        generator.temperature, generator.seed = (0.5, seed) if seed else (0.0, 0)
        answer, s = seconds(lambda: generator.generate([text])[0])
        return extract_sql(generator.answer_start + answer.text), s

    for n, e in enumerate([part[0], *part]):  # the first one only warms up
        path = db_path(e.db_id)

        def prompt(shown=(), best=None):
            return build_rag_prompt("ddl_inline", path, e.question, list(shown), tables=set(tables[e.id]["tables"][:best]) if best else None)

        prompts = [prompt(), prompt(best=5), prompt(best=3), *(prompt([solved[i] for i in ranked[m][e.id][:3]]) for m in ("random", "embed_masked"))]
        sqls, model_s, repair_s = [], [], []
        for text, seed in [*((p, 0) for p in prompts), *((prompts[0], s) for s in (1, 2, 3, 4))]:
            sql, s = ask(text, seed)
            sql, r = seconds(lambda: repair(path, sql))
            sqls.append(sql), model_s.append(s), repair_s.append(r)
        result, retry_s = execute(path, sqls[0], TIMEOUT_S), 0.0
        if needs_retry("invalid", result):
            chat = [{"role": "user", "content": prompts[0]}, {"role": "assistant", "content": sqls[0] or "SELECT"},
                    {"role": "user", "content": feedback("hint", path, sqls[0], result)}]
            retry_s = ask(chat)[1]
        (_, asked), first_s = seconds(lambda: first_that_finds(path, sqls))
        _, vote_s = seconds(lambda: vote(path, sqls, found_first=True))
        if n:
            rows.append({"model": model, "id": e.id, "model_s": model_s, "repair_s": repair_s, "retry_s": retry_s, "asked": asked,
                         "first_s": first_s, "vote_s": vote_s, "sql": sqls})
    return generator.settings(), rows


def measure() -> tuple[dict, list[dict]]:
    settings, rows = {}, []
    # A new process for every block, so that the memory of one model is free before the next one loads.
    with ProcessPoolExecutor(1, max_tasks_per_child=1, mp_context=get_context("spawn")) as pool:
        for job in (("original", 0, 25), ("fine-tuned", 0, 50), ("original", 25, 50)):
            settings[job[0]], part = pool.submit(block, job).result()
            rows += part
            print("timed", *job, flush=True)
    return {"split": "val", "sample": 50, "models": settings}, rows


if __name__ == "__main__":
    if "--show" not in sys.argv:
        if run.exists():
            raise SystemExit(f"{run} already exists")
        config, rows = measure()
        run.mkdir()
        write_json(run / "config.json", config)
        write_jsonl(run / "answers.jsonl", rows)
    rows, databases = read_jsonl(run / "answers.jsonl"), {e.id: e.db_id for e in load_split("val")}
    for r in rows:
        r["stop"] = early_stop(db_path(databases[r["id"]]), r["sql"])
    methods = {
        "one answer": lambda r: (r["model_s"][0], 1),
        "one answer, best 5 tables": lambda r: (r["model_s"][1], 1),
        "alias rule, then one retry with hint": lambda r: (r["model_s"][0] + r["repair_s"][0] + r["retry_s"], 1 + (r["retry_s"] > 0)),
        "first that finds something": lambda r: (sum(r["model_s"][:r["asked"]] + r["repair_s"][:r["asked"]]) + r["first_s"], r["asked"]),
        "vote with early stop": lambda r: (sum(r["model_s"][:r["stop"]] + r["repair_s"][:r["stop"]]) + r["vote_s"], r["stop"]),
        "vote, all 9": lambda r: (sum(r["model_s"] + r["repair_s"]) + r["vote_s"], 9),
    }
    print("| model | method | median | mean | 95% below | answers per question |\n|---|---|---|---|---|---|")
    for model in ("original", "fine-tuned"):
        for name, cost in methods.items():
            s, asked = zip(*(cost(r) for r in rows if r["model"] == model))
            print(f"| {model} | {name} | {median(s):.2f} s | {np.mean(s):.2f} s | {np.quantile(s, .95):.2f} s | {np.mean(asked):.2f} |")

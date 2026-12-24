"""Answer a split with solved train examples in the prompt, using the rankings saved by retrieve_examples.py.

python scripts/answer_rag.py --split train --sample 600 --methods random embed_masked --k 5
python scripts/answer_rag.py --methods random embed_masked --k 3        # all of val
python scripts/answer_rag.py --methods none --k 0 --tables 5            # no examples, only the 5 best tables
"""
from __future__ import annotations

import argparse
import json
import time

from querylift.batching import MAX_BATCH_SIZE, answer_split
from querylift.data import ROOT, db_path, load_split
from querylift.prompts import build_rag_prompt, build_turns, schema_text
from querylift.retrieval import hide_names, used_tables
from querylift.runs import evaluate_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[5], help="examples per prompt; 0 is the step 2 prompt")
    parser.add_argument("--place", choices=("before", "after"), default="before", help="examples before or after the schema")
    parser.add_argument("--style", choices=("plain", "schema", "hidden", "turns"), default="plain",
                        help="schema: each example with its own tables; hidden: neutral names in its SQL; turns: a finished chat turn with its own tables")
    parser.add_argument("--tables", type=int, help="show only this many tables, the best ones by retrieve_tables.py")
    parser.add_argument("--table-search", default="hybrid_values")
    parser.add_argument("--format", default="ddl_inline")
    parser.add_argument("--adapter", help="answer with a fine-tuned model, such as r16_all/step_5968")
    args = parser.parse_args()
    if args.tables and args.style == "turns":
        parser.error("--tables does not work with --style turns")
    from querylift.model import Generator

    name = args.split + (f"_{args.sample}" if args.sample else "")
    folder = ROOT / "data" / "retrieval"
    rankings = json.loads((folder / f"examples_{name}.json").read_text(encoding="utf-8"))

    def show(e) -> tuple[str, ...]:
        if args.style in ("schema", "turns"):
            return e.question, e.gold_sql, schema_text(args.format, db_path(e.db_id), used_tables(e.gold_sql))
        return e.question, hide_names(e.gold_sql) if args.style == "hidden" else e.gold_sql

    solved = {e.id: show(e) for e in load_split("train")}
    questions = load_split(args.split, args.sample)
    best_tables = {}
    if args.tables:
        found = json.loads((folder / f"tables_{name}.json").read_text(encoding="utf-8"))[args.table_search]
        best_tables = {(e.db_id, e.question): set(found[e.id]["tables"][:args.tables]) for e in questions}
    end = ("_after" if args.place == "after" else "") + (f"_{args.style}" if args.style != "plain" else "")
    end += f"_tables{args.tables}" if args.tables else ""
    style = {} if args.style == "plain" else {"style": args.style}  # runs made before this option have no such setting
    if args.tables:
        style |= {"tables": args.tables, "table_search": args.table_search}

    def prompt(db_id: str, question: str, shown: list[tuple[str, ...]]):
        if args.style == "turns":
            return build_turns(args.format, db_path(db_id), question, shown)
        return build_rag_prompt(args.format, db_path(db_id), question, shown, args.place, best_tables.get((db_id, question)))

    end += f"_ft-{args.adapter.replace('/step_', '-')}" if args.adapter else ""
    generator = Generator(adapter=ROOT / "adapters" / args.adapter if args.adapter else None)
    for method in args.methods:
        # A question that occurs twice for one database has the same ranking, so this key is enough.
        ranked = {(e.db_id, e.question): rankings[method][e.id] if method != "none" else [] for e in questions}
        for k in args.k:
            run_dir = ROOT / "runs" / f"{name}_rag_{method}_{k}{end}"
            start = time.perf_counter()
            answer_split(
                generator, run_dir, args.split,
                lambda db_id, question: prompt(
                    db_id, question, [solved[i] for i in ranked[db_id, question][:k]]),
                {"format": args.format, "rules": "none", "examples": method, "k": k, "place": args.place, **style},
                args.sample, MAX_BATCH_SIZE,
            )
            seconds = time.perf_counter() - start
            s = evaluate_run(run_dir, args.split, workers=8, sample=args.sample)
            print(f"{run_dir.name}: accuracy {s['execution_accuracy']['percent']}%, invalid {s['invalid_sql_percent']}%, "
                  f"{seconds:.0f} s, {generator.peak_memory_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()

"""Self-correction: show the model its own failed query and what went wrong, and let it try again.

Starts from the saved answers of a finished run. The conversation keeps all attempts so far. The model never sees the
gold query or its result.

python scripts/self_correct.py train_600_ddl_inline --feedback error hint blind
python scripts/self_correct.py val_ddl_inline --feedback hint --repair     # first the alias rule, then the model
python scripts/self_correct.py val_ddl_inline --rounds 0 --repair          # only the alias rule, needs no GPU
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from querylift.answers import extract_sql
from querylift.batching import MAX_BATCH_SIZE, MAX_BATCH_TOKENS, make_batches
from querylift.correct import FEEDBACK, TIMEOUT_S, TRIGGERS, choose_attempt, feedback, needs_retry, repair
from querylift.data import ROOT, db_path, load_split
from querylift.executor import execute
from querylift.prompts import build_rag_prompt
from querylift.runs import evaluate_run, read_jsonl, save_predictions


def run_sql(job):
    db, sql = job
    return execute(db_path(db), sql, TIMEOUT_S)


def fix_sql(job):
    db, sql = job
    return repair(db_path(db), sql)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="run without examples, inside runs/")
    parser.add_argument("--feedback", nargs="+", choices=FEEDBACK, default=["hint"])
    parser.add_argument("--trigger", choices=TRIGGERS, default="invalid")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repair", action="store_true", help="repair aliases by rule, before the model is asked")
    parser.add_argument("--style", choices=("chat", "fresh"), default="chat",
                        help="chat: attempts as turns of a conversation; fresh: all in one new message")
    parser.add_argument("--temperature", type=float, default=0.0, help="for the new attempts; 0 is greedy")
    args = parser.parse_args()

    base = json.loads((ROOT / "runs" / args.base / "config.json").read_text(encoding="utf-8"))
    if base.get("examples", "none") != "none":
        raise SystemExit("the base run must not contain examples")
    first = {p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / args.base / "predictions.jsonl")}
    questions = load_split(base["split"], base["sample"])
    shown = {}
    if base.get("tables"):
        name = base["split"] + (f"_{base['sample']}" if base["sample"] else "")
        found = json.loads((ROOT / "data" / "retrieval" / f"tables_{name}.json").read_text(encoding="utf-8"))
        shown = {e.id: set(found[base["table_search"]][e.id]["tables"][:base["tables"]]) for e in questions}
    prompts = {e.id: build_rag_prompt(base["format"], db_path(e.db_id), e.question, [], tables=shown.get(e.id)) for e in questions}
    db = {e.id: e.db_id for e in questions}

    generator = None
    with ProcessPoolExecutor(6) as pool:
        def finish(sql: dict) -> dict:
            """Repair if wanted, then run."""
            if args.repair:
                sql = dict(zip(sql, pool.map(fix_sql, [(db[i], s) for i, s in sql.items()], chunksize=8)))
            return {i: (s, r) for (i, s), r in zip(sql.items(), pool.map(run_sql, [(db[i], s) for i, s in sql.items()], chunksize=8))}

        start = finish(first)
        for kind in args.feedback if args.rounds else ["none"]:
            suffix = ("_repair" if args.repair else "") + (f"_{kind}" if args.rounds else "")
            suffix += (f"_{args.style}" if args.style != "chat" else "") + (f"_t{args.temperature}" if args.temperature else "")
            suffix += (f"_{args.trigger}" if args.trigger != "invalid" else "") + (f"_{args.rounds}" if args.rounds else "")
            folder = ROOT / "runs" / f"{args.base}_fix{suffix}"
            if (folder / "predictions.jsonl").exists():
                raise SystemExit(f"{folder} already exists")
            folder.mkdir(exist_ok=True)
            attempts = {i: [a] for i, a in start.items()}
            cost = {i: {"calls": 0, "prompt_tokens": 0, "new_tokens": 0} for i in first}
            settings = {}
            for n in range(1, args.rounds + 1):
                # With "all", a query is reviewed once; later rounds are only for queries that do not run.
                trigger = "invalid" if args.trigger == "all" and n > 1 else args.trigger
                open_ones = [i for i in first if needs_retry(trigger, attempts[i][-1][1])]
                if generator is None:
                    from querylift.model import Generator
                    generator = Generator(temperature=args.temperature, adapter=ROOT / "adapters" / base["adapter"] if base.get("adapter") else None)
                settings = generator.settings()
                chats = []
                for i in open_ones:
                    said = [(sql or "SELECT", feedback(kind, db_path(db[i]), sql, result)) for sql, result in attempts[i]]
                    if args.style == "fresh":
                        tried = "\n\n".join(f"An earlier attempt:\n{sql}\n{message}" for sql, message in said)
                        chats.append(f"{prompts[i]}\n\n{tried}")
                        continue
                    chat = [{"role": "user", "content": prompts[i]}]
                    for sql, message in said:
                        chat += [{"role": "assistant", "content": sql}, {"role": "user", "content": message}]
                    chats.append(chat)
                new = {}
                for batch in make_batches(generator.count_tokens(chats)) if chats else []:
                    for k, answer in zip(batch, generator.generate([chats[k] for k in batch])):
                        i = open_ones[k]
                        new[i] = extract_sql(generator.answer_start + answer.text)
                        cost[i]["calls"] += 1
                        cost[i]["prompt_tokens"] += answer.prompt_tokens
                        cost[i]["new_tokens"] += answer.new_tokens
                new = {i: new[i] for i in open_ones}
                for i, attempt in finish(new).items():
                    attempts[i].append(attempt)
                print(f"  round {n}: asked {len(open_ones)}, now running {sum(attempts[i][-1][1].status == 'ok' for i in open_ones)}", flush=True)
            rows = []
            for e in questions:
                chosen = choose_attempt([r for _, r in attempts[e.id]])
                rows.append({"id": e.id, "pred_sql": attempts[e.id][chosen][0], "gen_ms": None, "chosen": chosen, **cost[e.id],
                             "attempts": [{"sql": s, "status": r.status, "error": r.error} for s, r in attempts[e.id]]})
            config = {**{k: base[k] for k in ("split", "sample", "format")}, "tables": base.get("tables"), "base": args.base,
                      "feedback": kind, "trigger": args.trigger, "rounds": args.rounds, "repair": args.repair, "style": args.style,
                      "attempt_timeout_s": TIMEOUT_S, **({"adapter": base["adapter"]} if base.get("adapter") else {}), **settings, "max_batch_tokens": MAX_BATCH_TOKENS, "max_batch_size": MAX_BATCH_SIZE}
            save_predictions(folder, config, rows)
            s = evaluate_run(folder, base["split"], workers=6, sample=base["sample"])
            print(f"{folder.name}: accuracy {s['execution_accuracy']['percent']}%, invalid {s['invalid_sql_percent']}%, "
                  f"{sum(r['calls'] for r in rows)} more answers", flush=True)


if __name__ == "__main__":
    main()

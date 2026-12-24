"""Let the model answer a split and score the answers. Can be stopped and started again at any time.

python scripts/answer.py --formats ddl ddl_rows                      # all of val, into runs/val_ddl and runs/val_ddl_rows
python scripts/answer.py --formats ddl --split train --sample 600    # 600 fixed random train questions
"""
from __future__ import annotations

import argparse
import time

from querylift.batching import MAX_BATCH_SIZE, answer_split
from querylift.data import ROOT, db_path
from querylift.prompts import FORMATS, RULES, build_prompt
from querylift.runs import evaluate_run

STARTS = {"select": "SELECT", "fence": "```sql\n", "free": ""}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample", type=int, help="only this many random questions, the same ones every time")
    parser.add_argument("--start", choices=STARTS, default="select", help="how we begin the model's answer")
    parser.add_argument("--rules", choices=RULES, default="none", help="extra instructions in the prompt")
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=MAX_BATCH_SIZE)
    parser.add_argument("--name", default="", help="extra part of the run name, for unusual settings")
    args = parser.parse_args()

    from querylift.model import Generator  # not at the top: the scoring processes import this file too

    generator = Generator(STARTS[args.start], args.repetition_penalty, args.max_new_tokens)
    for format in args.formats:
        parts = [args.split, str(args.sample or ""), format, "" if args.start == "select" else args.start,
                 "" if args.rules == "none" else args.rules, args.name]
        run_dir = ROOT / "runs" / "_".join(p for p in parts if p)
        start = time.perf_counter()
        answer_split(
            generator, run_dir, args.split,
            lambda db_id, question: build_prompt(format, db_path(db_id), question, args.rules),
            {"format": format, "rules": args.rules}, args.sample, args.batch_size,
        )
        seconds = time.perf_counter() - start
        s = evaluate_run(run_dir, args.split, workers=8, sample=args.sample)
        print(f"{run_dir.name}: accuracy {s['execution_accuracy']['percent']}%, invalid {s['invalid_sql_percent']}%, "
              f"{seconds:.0f} s, {generator.peak_memory_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()

"""Answer a split several times with random word choices, as candidates for scripts/vote.py. Resumable.

python scripts/sample_answers.py --split train --sample 600 --temperature 0.5 1.0 --n 8
"""
from __future__ import annotations

import argparse
import time

from querylift.batching import answer_split
from querylift.data import ROOT, db_path
from querylift.prompts import build_prompt
from querylift.runs import evaluate_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--temperature", type=float, nargs="+", required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--format", default="ddl_inline")
    parser.add_argument("--adapter", help="answer with a fine-tuned model, such as r16_all/step_5968")
    args = parser.parse_args()
    from querylift.model import Generator

    generator = Generator(temperature=1.0, adapter=ROOT / "adapters" / args.adapter if args.adapter else None)
    end = f"_ft-{args.adapter.replace('/step_', '-')}" if args.adapter else ""
    name = args.split + (f"_{args.sample}" if args.sample else "")
    for generator.temperature in args.temperature:
        for generator.seed in range(1, args.n + 1):
            run_dir = ROOT / "runs" / f"{name}_{args.format}_t{generator.temperature}_s{generator.seed}{end}"
            start = time.perf_counter()
            answer_split(generator, run_dir, args.split, lambda db_id, q: build_prompt(args.format, db_path(db_id), q),
                         {"format": args.format, "rules": "none"}, args.sample)
            seconds = time.perf_counter() - start
            s = evaluate_run(run_dir, args.split, workers=6, sample=args.sample)
            print(f"{run_dir.name}: accuracy {s['execution_accuracy']['percent']}%, invalid {s['invalid_sql_percent']}%, "
                  f"{seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()

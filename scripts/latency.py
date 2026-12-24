"""Time how long one question takes when it is answered alone, as in the demo.

Every format answers the same random val questions. The formats take turns, so that a warming laptop
slows all of them alike. The time covers tokenizing and generation; the schema text is already in memory.

python scripts/latency.py --formats ddl ddl_rows --name latency_two    # measure, about 2 min per format
python scripts/latency.py --show                                       # print the saved measurement again
"""
from __future__ import annotations

import argparse
import time
from statistics import median

import numpy as np

from querylift.data import ROOT, db_path, load_split
from querylift.prompts import FORMATS, build_prompt
from querylift.runs import read_jsonl, write_json, write_jsonl


def measure(formats: list[str], n: int) -> tuple[dict, list[dict]]:
    from querylift.model import Generator  # not needed for --show

    generator = Generator()
    examples = load_split("val", n)
    for format in formats:  # the first calls are slower
        generator.generate([build_prompt(format, db_path(examples[0].db_id), examples[0].question)])
    rows = []
    for e in examples:
        for format in formats:
            prompt = build_prompt(format, db_path(e.db_id), e.question)
            start = time.perf_counter()
            answer = generator.generate([prompt])[0]
            ms = 1000 * (time.perf_counter() - start)
            rows.append({"format": format, "id": e.id, "ms": round(ms, 1), "prompt_tokens": answer.prompt_tokens,
                         "new_tokens": answer.new_tokens, "answer": answer.text})
    return {"split": "val", "sample": n, "formats": list(formats), "batch_size": 1, **generator.settings()}, rows


def show(rows: list[dict]) -> None:
    print("| format | questions | median | 95% below | prompt tokens, median | written tokens, median |\n|---|---|---|---|---|---|")
    for format in dict.fromkeys(r["format"] for r in rows):
        group = [r for r in rows if r["format"] == format]
        ms = [r["ms"] for r in group]
        print(f"| {format} | {len(group)} | {median(ms) / 1000:.1f} s | {np.quantile(ms, 0.95) / 1000:.1f} s | "
              f"{median(r['prompt_tokens'] for r in group):.0f} | {median(r['new_tokens'] for r in group):.0f} |")
    # Least squares: ms = fixed + per_prompt_token * prompt tokens + per_new_token * written tokens
    x = np.array([[1, r["prompt_tokens"], r["new_tokens"]] for r in rows], float)
    y = np.array([r["ms"] for r in rows])
    (fixed, read, write), *_ = np.linalg.lstsq(x, y, rcond=None)
    r2 = 1 - ((y - x @ [fixed, read, write]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"\n{fixed:.0f} ms + {read:.2f} ms per prompt token + {write:.1f} ms per written token (R² = {r2:.3f}); "
          f"writing one token takes as long as reading {write / read:.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--name", default="latency_val", help="folder name inside runs/")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    run = ROOT / "runs" / args.name
    if not args.show:
        if run.exists():
            raise SystemExit(f"{run} already exists. Choose another --name, or print it with --show.")
        config, rows = measure(args.formats, args.n)
        run.mkdir()
        write_json(run / "config.json", config)
        write_jsonl(run / "answers.jsonl", rows)
    show(read_jsonl(run / "answers.jsonl"))

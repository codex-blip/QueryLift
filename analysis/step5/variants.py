"""Compare fine-tuned models with each other, and show their accuracy by difficulty and by database.

python analysis/step5/variants.py r16_2400-2400 r4_2400-2400 r64_2400-2400 r16_1200-2400 r16_300-2400
"""
from __future__ import annotations

import sys

from querylift.data import ROOT
from querylift.runs import read_jsonl
from querylift.stats import difference


def main() -> None:
    names = sys.argv[1:]
    runs = {n: read_jsonl(ROOT / "runs" / f"val_rag_none_0_ft-{n}" / "scores.jsonl") for n in names}
    print(f"Difference between two models in points, with 95% intervals over databases\n| | {' | '.join(names[1:])} |\n|{'---|' * len(names)}")
    for i, a in enumerate(names[:-1]):
        cells = []
        for j, b in enumerate(names[1:], 1):
            d = difference(runs[a], runs[b]) if j > i else None
            cells.append(f"{d.estimate:+.1f} [{d.low:+.1f}, {d.high:+.1f}]" if d else "")
        print(f"| {a} minus | {' | '.join(cells)} |")
    runs = {"baseline": read_jsonl(ROOT / "runs" / "val_ddl_inline" / "scores.jsonl"), **runs}
    for key in ("hardness", "db_id"):
        print(f"\n| {key} | questions | {' | '.join(runs)} |\n|{'---|' * (len(runs) + 2)}")
        for value in sorted({s[key] for s in runs["baseline"]}):
            cells = []
            for scores in runs.values():
                group = [s["correct"] for s in scores if s[key] == value]
                cells.append(f"{100 * sum(group) / len(group):.1f}")
            print(f"| {value} | {len(group)} | {' | '.join(cells)} |")


if __name__ == "__main__":
    main()

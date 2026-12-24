"""Check the root causes that readers gave to the failures of a run, and count them.

python scripts/check_labels.py val_ddl analysis/step2/labels.jsonl --second analysis/step2/labels_second.jsonl
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from querylift.data import ROOT
from querylift.runs import read_jsonl
from querylift.stats import kappa


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder name inside runs/")
    parser.add_argument("labels", type=Path)
    parser.add_argument("--second", type=Path, help="labels of a second reader for some of the failures")
    args = parser.parse_args()

    causes = re.findall(r"^\| `(\w+)`", (args.labels.parent / "codebook.md").read_text(encoding="utf-8"), re.MULTILINE)
    failures = {s["id"]: s for s in read_jsonl(ROOT / "runs" / args.run / "scores.jsonl") if not s["correct"]}
    rows = read_jsonl(args.labels)
    labels = {r["id"]: r for r in rows}
    problems = [f"no label: {i}" for i in failures.keys() - labels.keys()]
    problems += [f"not a failure of this run: {i}" for i in labels.keys() - failures.keys()]
    problems += [f"{r['id']}: unknown cause {r['cause']!r} or {r['second']!r}" for r in rows
                 if r["cause"] not in causes or r["second"] not in [*causes, None]]
    if len(labels) != len(rows):
        problems.append("a failure has two labels")
    print("\n".join(problems) or "every failure has exactly one valid label")

    print("\n| root cause | failures | share | easy | medium | hard | extra |\n|---|---|---|---|---|---|---|")
    for cause, n in Counter(r["cause"] for r in rows).most_common():
        levels = Counter(failures[r["id"]]["hardness"] for r in rows if r["cause"] == cause and r["id"] in failures)
        print(f"| `{cause}` | {n} | {100 * n / len(rows):.1f}% | " + " | ".join(str(levels[h]) for h in ("easy", "medium", "hard", "extra")) + " |")

    if args.second:
        pairs = [(labels[r["id"]]["cause"], r["cause"]) for r in read_jsonl(args.second)]
        same = sum(a == b for a, b in pairs)
        print(f"\ntwo readers agree on {same} of {len(pairs)} ({100 * same / len(pairs):.0f}%), kappa {kappa(pairs):.2f}")
        print("most frequent disagreements:", Counter(tuple(sorted(p)) for p in pairs if p[0] != p[1]).most_common(6))

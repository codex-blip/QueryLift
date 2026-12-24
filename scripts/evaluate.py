"""Score a run folder: python scripts/evaluate.py runs/<name> --split val"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from querylift.runs import evaluate_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample", type=int, help="for a run on a random part of the split")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    summary = evaluate_run(args.run_dir, args.split, args.workers, args.sample)
    summary.pop("per_database")
    print(json.dumps(summary, indent=2))

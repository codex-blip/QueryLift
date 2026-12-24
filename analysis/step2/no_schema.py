"""Does the model already know the Spider databases? Ask the val questions without showing any schema.

A right answer then comes from lucky names in the question or from memory.
This is a check, not one of the candidate formats. Result: runs/val_no_schema
"""
from __future__ import annotations

from querylift.batching import answer_split
from querylift.data import ROOT
from querylift.runs import evaluate_run

if __name__ == "__main__":
    from querylift.model import Generator

    run_dir = ROOT / "runs" / "val_no_schema"
    answer_split(
        Generator(), run_dir, "val",
        lambda db_id, question: f"Write one SQLite query that answers this question:\n{question.strip()}",
        {"format": "no_schema", "rules": "none"},
    )
    print(evaluate_run(run_dir, "val", workers=8)["execution_accuracy"])

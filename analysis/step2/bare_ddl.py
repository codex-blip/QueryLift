"""Why does `ddl` beat `names`? Answer val with CREATE TABLE text that has the column names only, no types and no keys.

names -> bare: only the look changes. bare -> ddl: only the types and keys are added.
This is a control to explain a result, not one of the candidate formats. Result: runs/val_bare_ddl
"""
from __future__ import annotations

from querylift.batching import answer_split
from querylift.data import ROOT, db_path
from querylift.prompts import _name
from querylift.runs import evaluate_run
from querylift.schema import read_schema


def make_prompt(db_id: str, question: str) -> str:
    tables = (
        f"CREATE TABLE {_name(t.name)} (\n" + ",\n".join(f"  {_name(c.name)}" for c in t.columns) + "\n);"
        for t in read_schema(db_path(db_id))
    )
    return "\n\n".join(tables) + f"\n\nWrite one SQLite query that answers this question:\n{question.strip()}"


if __name__ == "__main__":
    from querylift.model import Generator

    run_dir = ROOT / "runs" / "val_bare_ddl"
    answer_split(Generator(), run_dir, "val", make_prompt, {"format": "bare_ddl", "rules": "none"})
    print(evaluate_run(run_dir, "val", workers=8)["execution_accuracy"])

"""Points for repeating a mistake of the gold query. The altered copies (altered.py) cannot notice them: both queries change together.

1. flight_2 stores city names and airport codes with a stray space ('Anthony '), so many gold queries find nothing.
   Here a copy of the database is repaired, and the saved answers are scored on it.
2. In the other databases the question and the gold query were read for every question that only one of the two systems
   gets right (shared_mistakes.jsonl).

Written after the final test. It changes no answer and no score.

python analysis/step6/gold_mistakes.py   # 5 s
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "analysis" / "step6"))
from table import SHARES, show  # noqa: E402

from querylift.data import db_path, load_split  # noqa: E402
from querylift.evaluator import compare_results, has_top_level_order_by, score_prediction  # noqa: E402
from querylift.executor import execute  # noqa: E402
from querylift.runs import read_jsonl  # noqa: E402
from querylift.stats import accuracy, difference  # noqa: E402

DB = "flight_2"


def repair(target: Path) -> int:
    """A copy of the database without spaces at the ends of its texts. Returns the number of repaired values."""
    shutil.copyfile(db_path(DB), target)
    with closing(sqlite3.connect(target)) as conn:
        columns = [(t, c[1]) for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
                   for c in conn.execute(f'PRAGMA table_info("{t}")')]
        n = sum(conn.execute(f'UPDATE "{t}" SET "{c}" = trim("{c}") WHERE typeof("{c}") = \'text\' AND "{c}" <> trim("{c}")').rowcount for t, c in columns)
        conn.commit()
    return n


def main() -> None:
    questions = load_split("dev")
    systems = {(model, part): name for (split, model), names in SHARES.items() if split == "dev"
               for part, name in zip(("one answer", "alias rule only", "first that finds something"), names) if part != "alias rule only"}
    baseline, final = ("original", "one answer"), ("fine-tuned", "first that finds something")
    answer = {key: {p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / name / "predictions.jsonl")} for key, name in systems.items()}
    right = {key: {s["id"]: bool(s["correct"]) for s in read_jsonl(ROOT / "runs" / name / "scores.jsonl")} for key, name in systems.items()}
    luck = {(r["id"], r["answer"]) for r in read_jsonl(ROOT / "analysis" / "step6" / "altered_labels.jsonl") if r["label"] == "luck"}
    read = read_jsonl(ROOT / "analysis" / "step6" / "shared_mistakes.jsonl")
    shared = {key: {r["id"] for r in read if name in r["shared_by"]} for key, name in ((baseline, "baseline"), (final, "final"))}
    assert all(right[key][i] for key, ids in shared.items() for i in ids)

    mine = [e for e in questions if e.db_id == DB]
    with tempfile.TemporaryDirectory() as folder:
        clean = Path(folder) / "clean.sqlite"
        n = repair(clean)

        def changes(e) -> bool:
            """The gold query gives another result as soon as the database is repaired. Spaces in the result itself do not count."""
            before, after = execute(db_path(DB), e.gold_sql), execute(clean, e.gold_sql)
            rows = [tuple(v.strip() if isinstance(v, str) else v for v in row) for row in before.rows]
            return not compare_results(after.rows, rows, len(after.columns), len(before.columns), has_top_level_order_by(e.gold_sql)).equal

        wrong_gold = {e.id for e in mine if changes(e)}
        repaired = {key: {e.id: score_prediction(clean, e.gold_sql, answer[key][e.id]).correct for e in mine} for key in systems}

    print(f"{DB}: {n:,} values with a stray space. After the repair the gold query has another result for {len(wrong_gold)} of {len(mine)} questions.\n")
    print("| model | method | right | of these with a wrong gold result | right on the repaired copy |\n|---|---|---|---|---|")
    for key in systems:
        print(f"| {key[0]} | {key[1]} | {sum(right[key][e.id] for e in mine)} | {sum(right[key][i] for i in wrong_gold)} | {sum(repaired[key].values())} |")

    only = {key: {e.id for e in questions if right[key][e.id] and not right[other][e.id]} for key, other in ((baseline, final), (final, baseline))}
    print(f"\nOther databases: points for a mistake that the answer shares with the gold query: baseline {len(shared[baseline])}, final system {len(shared[final])}. "
          f"Among the questions that only this system gets right ({len(only[baseline])} and {len(only[final])} in all databases): {len(shared[baseline] & only[baseline])} and {len(shared[final] & only[final])}")

    def rows(key, without_shared: bool) -> list[dict]:
        def good(e) -> bool:
            if e.db_id == DB:
                return repaired[key][e.id]
            return right[key][e.id] and (e.id, answer[key][e.id]) not in luck and not (without_shared and e.id in shared[key])
        return [{"id": e.id, "db_id": e.db_id, "correct": good(e)} for e in questions]

    print("\n| flight_2 on the repaired copy, the others without the lucky answers | baseline | final system | difference |\n|---|---|---|---|")
    for text, without_shared in (("", False), ("and without the shared mistakes", True)):
        a, b = rows(baseline, without_shared), rows(final, without_shared)
        print(f"| {text} | {accuracy(a)} | {accuracy(b)} | {show(difference(b, a))} |")


if __name__ == "__main__":
    main()

"""How many right answers are right only by luck? Every right answer runs again on altered copies of its database.

One small database cannot prove that a query is right: `Region = 'Africa'` and `Continent = 'Africa'` can find the same
countries. So we make copies with other rows and mixed-up values, and look whether the answer still gives the same result
as the gold query. The idea is that of test-suite accuracy (Zhong, Yu and Klein 2020, arXiv 2010.02840). The copies are our own.

Another result on a copy is not yet a mistake: two answers may only differ when names repeat. So the answers that fail on a
copy were read one by one (rules in altered_codebook.md, labels in altered_labels.jsonl).

An answer that repeats a mistake of the gold query gives the same result on every copy: see gold_mistakes.py.

Written after the final test. It changes no answer and no score.

python analysis/step6/altered.py               # the tables, 40 s
python analysis/step6/altered.py --out x.jsonl # the answers that match the gold query only on the real database, for reading
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[2]
sys.path += [str(ROOT / "scripts"), str(ROOT / "analysis" / "step6")]
from crosscheck_official import edits  # noqa: E402
from table import SHARES, show  # noqa: E402

from querylift.ambiguity import is_ambiguous, reordered_copies  # noqa: E402
from querylift.data import db_path, load_split  # noqa: E402
from querylift.evaluator import compare_results, has_top_level_order_by, score_prediction  # noqa: E402
from querylift.executor import execute  # noqa: E402
from querylift.runs import read_jsonl, write_jsonl  # noqa: E402
from querylift.schema import Table, read_schema  # noqa: E402
from querylift.stats import accuracy, difference, kappa  # noqa: E402

COPIES = 60
CHUNK = 5  # copies per job
MAX_ROWS = 2_000  # per table. Only two databases have larger tables
TIMEOUT_S = 5.0


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def constants(queries: list[str]) -> dict[str, list]:
    """Column name -> the values that the gold queries compare it with. Numbers also one lower and one higher."""
    found = defaultdict(set)
    for sql in queries:
        for node in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Predicate):
            parts = [node.this, node.args.get("expression"), node.args.get("low"), node.args.get("high"), *node.args.get("expressions", [])]
            names = [p.name.lower() for p in parts if isinstance(p, exp.Column) and not p.this.quoted]
            for p in parts:
                if isinstance(p, exp.Column) and p.this.quoted or isinstance(p, exp.Literal) and p.is_string:
                    values = [p.name.strip("%")]
                elif isinstance(p, exp.Literal):
                    number = float(p.name) if "." in p.name else int(p.name)
                    values = [number - 1, number, number + 1]
                else:
                    continue
                for name in names:
                    found[name].update(values)
    return {name: sorted(values, key=str) for name, values in found.items()}


def read_rows(db: Path, tables: tuple[Table, ...]) -> dict[str, list[tuple]]:
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
        conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        return {t.name: conn.execute(
            f"SELECT {', '.join(quote(c.name) for c in t.columns)} FROM {quote(t.name)} ORDER BY (rowid * 617) % 1009, rowid LIMIT {MAX_ROWS}"
        ).fetchall() for t in tables}


def alter(tables: tuple[Table, ...], rows: dict[str, list[tuple]], known: dict[str, list], rng: random.Random) -> dict[str, list[list]]:
    """Other rows with the same rules: primary keys stay unique, and every foreign key points to a row that exists."""
    place = {t.name: {c.name.lower(): i for i, c in enumerate(t.columns)} for t in tables}
    keys = {t.name: {place[t.name][c.lower()] for c in t.primary_key} for t in tables}
    for t in tables:
        for key in t.foreign_keys:
            keys[t.name] |= {place[t.name][c.lower()] for c in key.columns}
            keys[key.table] |= {place[key.table][c.lower()] for c in key.ref_columns}

    new = {}
    for t in tables:
        old = rows[t.name]
        new[t.name] = mine = [list(row) for row in rng.sample(old, max(min(2, len(old)), round(len(old) * rng.uniform(0.5, 1))))]
        for i, column in enumerate(t.columns):
            change = "keep" if i in keys[t.name] else rng.choice(("keep", "shuffle", "draw", "constants"))
            special = known.get(column.name.lower()) if change == "constants" else None
            values = [row[i] for row in mine]
            if change == "shuffle":
                rng.shuffle(values)
            elif change != "keep":
                values = [rng.choice(special) if special and rng.random() < 0.3 else rng.choice(old)[i] for _ in mine]
            for row, value in zip(mine, values):
                row[i] = value

    redraw = {(t.name, k): rng.random() < 0.5 for t in tables for k in range(len(t.foreign_keys))}
    for attempt in range(5):  # a repaired key can itself be the target of another one
        for t in tables:
            for k, key in enumerate(t.foreign_keys):
                here = [place[t.name][c.lower()] for c in key.columns]
                there = [place[key.table][c.lower()] for c in key.ref_columns]
                targets = [tuple(row[i] for i in there) for row in new[key.table]]
                exists = set(targets)
                for row in new[t.name] if targets else []:
                    value = tuple(row[i] for i in here)
                    if None not in value and (value not in exists or attempt == 0 and redraw[t.name, k]):
                        for i, v in zip(here, rng.choice(targets)):
                            row[i] = v
    return new


def write(target: Path, tables: tuple[Table, ...], rows: dict[str, list[list]]) -> None:
    with closing(sqlite3.connect(target, isolation_level=None)) as conn:
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("BEGIN")
        for t in tables:
            conn.execute(t.sql)
            conn.executemany(f"INSERT OR IGNORE INTO {quote(t.name)} VALUES ({', '.join('?' * len(t.columns))})", rows[t.name])
        conn.execute("COMMIT")


def distinct_never_matters(db_id: str, sql: str) -> bool:
    """The query gives one row, or its rows show a key and so are never equal."""
    query = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(query, exp.Select):
        return False
    shown = [e.unalias() for e in query.expressions]
    names, group = {e.name.lower() for e in shown if isinstance(e, exp.Column)}, query.args.get("group")
    if group is not None:
        return {e.name.lower() for e in group.expressions} <= names
    if all(isinstance(e, exp.AggFunc) for e in shown):
        return True
    used = {t.name.lower() for t in query.find_all(exp.Table)}
    key = next(({c.lower() for c in t.primary_key} for t in read_schema(db_path(db_id)) if used == {t.name.lower()}), set())
    return bool(key) and (key <= names or any(isinstance(e, exp.Star) for e in shown))


def check(job: tuple[str, int, dict[str, list[str]], dict[str, list]]) -> list[tuple]:
    """(database, gold query, query, copy, the gold query finds something, same result, what differs) for every pair and copy.
    Without a clear gold result, or if the query takes too long, "same result" is None."""
    db_id, first, pairs, known = job
    tables = read_schema(db_path(db_id))
    rows, out = read_rows(db_path(db_id), tables), []
    for copy in range(first, first + CHUNK):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "copy.sqlite"
            write(db, tables, alter(tables, rows, known, random.Random(f"{db_id} {copy}")))
            orders = reordered_copies(db, Path(folder))
            for gold_sql, queries in pairs.items():
                gold = execute(db, gold_sql, TIMEOUT_S)
                usable = gold.status == "ok" and is_ambiguous(db, orders, gold_sql, TIMEOUT_S) is False
                for sql in queries:
                    same = shown = None
                    if usable:
                        mine = execute(db, sql, TIMEOUT_S)
                        same = None if mine.status == "timeout" else mine.status == "ok" and compare_results(
                            gold.rows, mine.rows, len(gold.columns), len(mine.columns), has_top_level_order_by(gold_sql)).equal
                        shown = None if same is not False else [f"{len(r.rows)} rows: {r.rows[:4]}"[:300] if r.status == "ok" else r.error for r in (gold, mine)]
                    out.append((db_id, gold_sql, sql, copy, bool(gold.rows), same, shown))
    return out


def matches(job) -> bool:
    db_id, gold_sql, sql = job
    return score_prediction(db_path(db_id), gold_sql, sql).correct


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    questions = load_split("dev")
    runs = {(model, part): name for (split, model), names in SHARES.items() if split == "dev"
            for part, name in zip(("one answer", "alias rule only", "first that finds something"), names)}
    right = {}  # run -> {id: sql} of the right answers
    for name in runs.values():
        ok = {s["id"] for s in read_jsonl(ROOT / "runs" / name / "scores.jsonl") if s["correct"]}
        right[name] = {p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / name / "predictions.jsonl") if p["id"] in ok}

    with ProcessPoolExecutor(16) as pool:
        # A test of the test: wrong versions of the gold queries that the real database does not notice
        golds = sorted({(e.db_id, e.gold_sql) for e in questions})
        changed = [(db_id, gold, kind, sql) for db_id, gold in golds for kind, sql in edits(gold).items()]
        same = list(pool.map(matches, [(db_id, gold, sql) for db_id, gold, _, sql in changed], chunksize=16))
        changed = [c for c, ok in zip(changed, same) if ok]

        pairs: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
        for e in questions:
            pairs[e.db_id][e.gold_sql] |= {mine[e.id] for mine in right.values() if e.id in mine}
        for db_id, gold, _, sql in changed:
            pairs[db_id][gold].add(sql)
        jobs = [(db_id, first, {g: sorted(q) for g, q in sorted(mine.items())}, constants(list(mine)))
                for db_id, mine in sorted(pairs.items()) for first in range(0, COPIES, CHUNK)]
        random.Random(0).shuffle(jobs)  # slow databases should not all come at the end
        results = [row for rows in pool.map(check, jobs) for row in rows]

    tested, failed, found = Counter(), defaultdict(dict), Counter()
    for db_id, gold, sql, copy, finds, ok, shown in results:
        key = db_id, gold, sql
        tested[key] += ok is not None
        found[key] += ok is not None and finds
        if ok is False:
            failed[key][copy] = shown

    if args.out:
        rows = []
        for e in questions:
            for sql in sorted({mine[e.id] for mine in right.values() if e.id in mine}):
                bad = failed[e.db_id, e.gold_sql, sql]
                if bad:
                    gold_rows, my_rows = bad[min(bad)]
                    rows.append({"id": e.id, "db": e.db_id, "question": e.question, "gold": e.gold_sql, "answer": sql, "copies_that_differ":
                                 f"{len(bad)} of {tested[e.db_id, e.gold_sql, sql]}", "gold_result_there": gold_rows, "answer_result_there": my_rows})
        random.Random(0).shuffle(rows)  # so that a reader cannot guess the model from the order
        write_jsonl(args.out, rows)
        return print(len(rows), "answers written")

    enough = {e.id for e in questions if any(found[k] >= 5 for k in [(e.db_id, e.gold_sql, q) for q in pairs[e.db_id][e.gold_sql]])}
    print(f"{COPIES} copies of each of {len(pairs)} databases. Questions whose gold query finds something on at least 5 usable copies: {len(enough)}\n")
    print("| changed gold queries with the right result on the real database | queries | noticed by the copies |\n|---|---|---|")
    for kind in dict.fromkeys(c[2] for c in changed):
        mine = [(db_id, gold, sql) for db_id, gold, k, sql in changed if k == kind and tested[db_id, gold, sql]]
        print(f"| {kind} | {len(mine)} | {sum(bool(failed[k]) for k in mine)} |")
        if kind == "DISTINCT toggled":
            print(f"| of these, `DISTINCT` can never matter | {sum(distinct_never_matters(d, g) for d, g, _ in mine)} | {sum(distinct_never_matters(d, g) for d, g, q in mine if failed[d, g, q])} |")

    read = read_jsonl(ROOT / "analysis" / "step6" / "altered_labels.jsonl")
    label = {(r["id"], r["answer"]): r["label"] for r in read}
    unread = sorted({(e.id, mine[e.id]) for mine in right.values() for e in questions if e.id in mine and failed[e.db_id, e.gold_sql, mine[e.id]]} - set(label))
    if unread:
        raise SystemExit(f"{len(unread)} answers fail on a copy and have no label yet, first {unread[0]}. Write them with --out, read them and add them to altered_labels.jsonl.")
    print(f"\n{len(read)} different answers fail on a copy: " + ", ".join(f"{n} {name}" for name, n in Counter(label.values()).most_common())
          + f". Two readers agree on {sum(r['readers'][0] == r['readers'][1] for r in read)}, kappa {kappa([tuple(r['readers']) for r in read]):.2f}")
    writers = defaultdict(set)
    for (model, _), name in runs.items():
        for i, sql in right[name].items():
            writers[i, sql].add(model)
    known = [(sql, *writers[i, sql]) for i, sql in label if len(writers[i, sql]) == 1]
    guessed = sum(bool(re.search(r"\b(count|sum|avg|min|max)\(", sql)) == (model == "fine-tuned") for sql, model in known)
    print(f"The readers did not see the model, but its style shows it often: `count(` in small letters or not guesses it for {guessed} of {len(known)}")
    print("\n| model | method | right on the real database | differs on a copy | right by luck | right without luck | difference to the first row |\n|---|---|---|---|---|---|---|")
    clean, where = {}, {}
    for (model, part), name in runs.items():
        differs = {e.id for e in questions if e.id in right[name] and failed[e.db_id, e.gold_sql, right[name][e.id]]}
        luck = {i for i in differs if label[i, right[name][i]] == "luck"}
        clean[model, part] = rows = [{"id": e.id, "db_id": e.db_id, "correct": e.id in right[name] and e.id not in luck} for e in questions]
        where[model, part] = sum(e.db_id == "flight_2" for e in questions if e.id in luck), len(luck)
        print(f"| {model} | {part} | {len(right[name])} ({100 * len(right[name]) / len(questions):.1f}%) | {len(differs)} | {len(luck)} | {accuracy(rows)} | "
              f"{show(difference(rows, clean['original', 'one answer']))} |")
    print("\nLucky answers in flight_2 and in the 19 other databases: " + "; ".join(f"{model}, {part}: {n} and {of - n}" for (model, part), (n, of) in where.items()))
    tuned, again = (clean[key] for key in (("fine-tuned", "one answer"), ("original", "first that finds something")))
    print(f"Without luck, fine-tuned with one answer minus original with first that finds something: {show(difference(tuned, again))}, "
          f"without flight_2 {show(difference(*([s for s in run if s['db_id'] != 'flight_2'] for run in (tuned, again))))}")
    base, final = ([s for s in clean[key] if s["db_id"] != "flight_2"] for key in (("original", "one answer"), ("fine-tuned", "first that finds something")))
    print(f"Without luck and without flight_2: {accuracy(base)} -> {accuracy(final)}, {show(difference(final, base))}")
    base, final = ([{**s, "correct": s["id"] in right[runs[key]]} for s in clean[key] if s["db_id"] != "flight_2"]
                   for key in (("original", "one answer"), ("fine-tuned", "first that finds something")))
    print(f"With luck, without flight_2: {accuracy(base)} -> {accuracy(final)}, {show(difference(final, base))}")


if __name__ == "__main__":
    main()

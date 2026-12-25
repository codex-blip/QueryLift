"""Build the data of the public website in docs/ from the saved runs of the final test. Needs no GPU, about 10 s.

The website has no model. It shows the saved answers to all 1,034 test questions, and runs their SQL in the visitor's browser on
copies of the databases. docs/index.html, site.css, site.js and worker.js are written by hand; everything else comes from here.

python scripts/build_site.py                      # --out <folder> writes a copy there, and docs/ stays as it is
python -m http.server 8020 --directory docs       # then open http://127.0.0.1:8020
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from querylift.assistant import VOTERS, as_table, same_result
from querylift.correct import is_empty, repair, run_once
from querylift.data import ROOT, SPLITS, db_path, load_split
from querylift.executor import execute
from querylift.retrieval import used_tables
from querylift.runs import read_jsonl
from querylift.schema import read_schema
from querylift.stats import accuracy, difference

sys.path.insert(0, str(ROOT / "analysis" / "step6"))
from table import NO_RULE, SHARES, folder  # noqa: E402

DOCS = ROOT / "docs"
END = "_ft-r16_all-11936"
LARGEST_DB = 5_000_000  # bytes; the results of larger databases are saved in the page instead
SAVED_ROWS = 50
SHOWN_METHODS = ("one", "tables5", "similar3", "rule", "retry", "first_9", "votefound_9")
CAUSES = {
    "gold_wrong": "The reference query is wrong, the returned result is right", "ambiguous": "The question can be read in more than one way",
    "missing_table": "A table was left out", "wrong_column": "The wrong column or table was used", "aggregation": "Wrong counting, grouping or averaging",
    "output_shape": "Extra or missing columns, or repeated rows", "wrong_condition": "A wrong or missing filter",
    "column_not_there": "A column was used in a table that does not have it", "order_limit": "Wrong sorting or limit",
    "set_logic": "“Both”, “never” or “all” was translated wrongly", "wrong_join": "Tables were connected with the wrong columns",
    "wrong_value": "A value was written differently from the database", "extra_join": "A table that is not needed was joined",
    "guessed_code": "A code was guessed instead of looked up", "alias_swap": "The wrong table alias was used",
    "dialect": "Syntax that SQLite does not have", "other": "Another reason",
}
STRAY_SPACES = " The reference query finds nothing here either, because this database stores codes and cities with a stray space."


def for_visitors(note: str) -> str:
    """The page says "reference query" and never "gold". Some notes begin with a name, which keeps its small letter."""
    note = re.sub(r"\b([Gg])old\b", lambda m: "Reference" if m[1] == "G" else "reference", note)
    first = note.split()[0]
    return (note if re.search(r"[_.(]", first) else note[0].upper() + note[1:]) + ("" if note.endswith(".") else ".")


def answers(run: str) -> dict[str, str | None]:
    return {p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")}


def scores(method: str, tuned: bool) -> list[dict]:
    model = "dev", "fine-tuned" if tuned else "original"
    single = {"rule": SHARES[model][1], "again": NO_RULE[model]}
    return read_jsonl((ROOT / "runs" / single[method] if method in single else folder(method, tuned)) / "scores.jsonl")


def look(job: tuple[str, list[str | None], int, str | None, str | None, str, bool]) -> tuple[list[dict], bool, dict, dict | None]:
    """What came out of the attempts, whether the vote agrees, and the original model's answer; for large databases also the results."""
    db, written, winner, voted, baseline, gold, save = job
    path, attempts = db_path(db), []
    ran = {baseline: execute(path, baseline)}  # with the limit of the scoring, 30 s. The attempts have the 5 s of the method

    def outcome(sql):
        r = run_once(path, sql, ran)
        return {"sql": sql, "status": r.status, "rows": len(r.rows), "empty": r.status == "ok" and is_empty(r), **({"error": r.error} if r.error else {})}

    for sql in written:
        fixed = repair(path, sql, ran)
        attempts.append({**outcome(fixed), **({"repaired": True} if fixed != sql else {})})

    def table(sql):
        t = as_table(execute(path, sql))
        return {**t, "rows": t["rows"][:SAVED_ROWS]}

    agrees = same_result(run_once(path, voted, ran), run_once(path, attempts[winner]["sql"], ran))
    return attempts, agrees, outcome(baseline), {s: table(s) for s in dict.fromkeys([gold, baseline, *(a["sql"] for a in attempts)]) if s} if save else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DOCS)
    out = parser.parse_args().out
    questions = load_split("dev")
    voters = [answers(f"dev_{name}{END}") for name in (
        "rag_none_0", "rag_none_0_tables5", "rag_none_0_tables3", "rag_random_3", "rag_embed_masked_3", *(f"ddl_inline_t0.5_s{s}" for s in (1, 2, 3, 4)))]
    assert len(voters) == len(VOTERS)
    final = {p["id"]: p for p in read_jsonl(folder("first_9", True) / "predictions.jsonl")}
    vote = {p["id"]: p for p in read_jsonl(folder("votefound_9", True) / "predictions.jsonl")}
    scored = {tuned: {s["id"]: s for s in scores(m, tuned)} for m, tuned in (("one", False), ("first_9", True))}
    baseline = answers("dev_rag_none_0")
    labels = {r["id"]: r for r in read_jsonl(ROOT / "analysis" / "step6" / "labels.jsonl")}
    luck = {(r["id"], r["answer"]): for_visitors(r["note"]) + (STRAY_SPACES if r["db"] == "flight_2" else "")
            for r in read_jsonl(ROOT / "analysis" / "step6" / "altered_labels.jsonl") if r["label"] == "luck"}
    orders = json.loads((ROOT / "data" / "retrieval" / "tables_dev.json").read_text(encoding="utf-8"))["hybrid_values"]
    databases = sorted({e.db_id for e in questions})
    tables = {db: read_schema(db_path(db)) for db in databases}
    names = {db: {t.name.lower(): t.name for t in tables[db]} for db in databases}  # the search writes names in lower case
    large = {db for db in databases if db_path(db).stat().st_size > LARGEST_DB}

    jobs = [(e.db_id, [v[e.id] for v in voters[:final[e.id]["asked"]]], final[e.id]["winner"], vote[e.id]["pred_sql"], baseline[e.id], e.gold_sql,
             e.db_id in large) for e in questions]
    with ProcessPoolExecutor(6) as pool:
        looked = list(pool.map(look, jobs, chunksize=4))

    rows, saved = [], {}
    for e, (attempts, agrees, first, results) in zip(questions, looked):
        f = final[e.id]
        if attempts[f["winner"]]["sql"] != f["pred_sql"]:
            raise SystemExit(f"{e.id}: the attempts do not lead to the saved answer")
        now, then = (attempts[f["winner"]]["status"], first["status"]), (scored[True][e.id]["pred_status"], scored[False][e.id]["pred_status"])
        if now != then:
            raise SystemExit(f"{e.id}: the queries of the system and of the original model now end with {now}, in the final test with {then}. Is the computer busy?")
        saved |= results or {}
        reason, by_luck, first_by_luck = labels.get(e.id), luck.get((e.id, f["pred_sql"])), luck.get((e.id, baseline[e.id]))
        rows.append({
            "id": e.id, "db": e.db_id, "q": e.question, "level": e.hardness, "gold": e.gold_sql, "right": bool(scored[True][e.id]["correct"]), "winner": f["winner"],
            "attempts": attempts, "original": {**first, "right": bool(scored[False][e.id]["correct"]), **({"luck": first_by_luck} if first_by_luck else {})}, "agree": max(vote[e.id]["groups"], default=0), "voted": agrees,
            "tables": [names[e.db_id][t.lower()] for t in orders[e.id]["tables"]], "used": sorted(used_tables(f["pred_sql"])) if f["pred_sql"] else [],
            **({"why": CAUSES[reason["cause"]], "note": for_visitors(reason["note"])} if reason else {"why": "Right only by luck", "note": by_luck} if by_luck else {}),
        })
    results = []
    for m in SHOWN_METHODS:
        results.append({"method": m, **{name: [i.estimate, i.low, i.high] for name, i in zip(("original", "tuned"), (accuracy(scores(m, t)) for t in (False, True)))}})
    related = set(json.loads((SPLITS / "manifest_dev.json").read_text(encoding="utf-8"))["related_databases_in_train"])

    def gain(method, tuned, databases=databases):
        return difference(*([s for s in scores(*run) if s["db_id"] in databases] for run in ((method, tuned), ("one", False))))

    whole, near, far = gain("first_9", True), gain("first_9", True, related), gain("first_9", True, set(databases) - related)
    share = {r["method"]: r for r in results}
    widths = [w for r in results for v, low, high in (r["original"], r["tuned"]) for w in (v - low, high - v)]

    html = (DOCS / "index.html").read_text(encoding="utf-8")
    faulty = sum(labels[r["id"]]["cause"] == "gold_wrong" for r in rows if not r["right"])
    asked = sum(len(r["attempts"]) for r in rows) / len(rows)
    before, after = f"{share['one']['original'][0]:.1f}%", f"{share['first_9']['tuned'][0]:.1f}%"
    number = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    wrong = sum(not r["right"] for r in rows)
    lucky, lucky_before = sum(r["right"] and "why" in r for r in rows), sum("luck" in r["original"] for r in rows)
    typed = (f"<span>{before}</span>", f"<strong>{after}</strong>", f"from {before} to {after}", f"{whole.estimate:.1f} points", f"{whole.low:.1f} to {whole.high:.1f}",
             f"Fine-tuning alone brings {gain('one', True).estimate:.1f} points", f"The rule and asking again bring {gain('first_9', False).estimate:.1f} points without",
             f"Alone, the rule brings {gain('rule', False).estimate:.1f} and asking again {gain('again', False).estimate:.1f}.", f"by {min(widths):.0f} to {max(widths):.0f} points",
             f"{number[len(related)].title()} of the {len(databases)} databases", f"The gain is {near.estimate:.1f} points there and {far.estimate:.1f} points on the others",
             f"{len(rows):,} questions about {len(databases)} databases", f"All {len(rows):,} test answers", f"For {faulty} of the {wrong} wrong answers", f"At least {lucky} of the {len(rows) - wrong} right answers",
             f"for the original model it is {lucky_before} of {sum(r['original']['right'] for r in rows)}",
             f"one answer in {number[round(len(rows) / wrong)]} is wrong", f"At most {len(VOTERS)} answers, {asked:.1f} on average", f"{len(load_split('train')):,} questions about other databases")
    for text in typed:  # every result that is typed in the page
        if text not in html:
            raise SystemExit(f"docs/index.html does not say {text!r}")
    decimals = r"\d[\d,]*\.\d+%?|\d+%"  # and no other: names (Qwen2.5-Coder-1.5B, CC BY-SA 4.0), the scale (60%), the level of the intervals (95%)
    unknown = set(re.findall(decimals, re.sub(r"<link[^>]*>", "", html))) - set(re.findall(decimals, " ".join(typed))) - {"2.5", "1.5", "4.0", "60%", "95%"}
    if unknown:
        raise SystemExit(f"docs/index.html has numbers that no run gives: {sorted(unknown)}")

    for name in ("data", "db"):
        shutil.rmtree(out / name, ignore_errors=True)
        (out / name).mkdir(parents=True)
    for db in databases:
        if db not in large:
            shutil.copyfile(db_path(db), out / "db" / f"{db}.sqlite")
    shutil.copyfile(ROOT / "app" / "static" / "style.css", out / "style.css")

    def write(name: str, value) -> None:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        (out / "data" / name).write_text(re.sub(r"[\ud800-\udfff]", "\ufffd", text), encoding="utf-8")

    write("questions.json", {
        "voters": [label for label, *_ in VOTERS], "results": results, "questions": rows,
        "databases": {db: {"tables": {t.name: [c.name for c in t.columns] for t in tables[db]}, "saved": db in large} for db in databases},
    })
    write("results_large.json", saved)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{len(rows)} questions, {len(databases) - len(large)} databases, {size / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()

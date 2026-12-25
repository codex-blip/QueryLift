"""The public website in docs/: what it shows must be what the saved runs say. Contract in SPEC.md. No browser needed."""
import json
import re
import subprocess
import sys

import pytest

from querylift.assistant import same_result
from querylift.data import ROOT, db_path
from querylift.executor import execute
from querylift.runs import read_jsonl

DOCS = ROOT / "docs"
FINAL, VOTE, ORIGINAL = "dev_first_9_ft-r16_all-11936", "dev_votefound_9_ft-r16_all-11936", "dev_rag_none_0"

pytestmark = pytest.mark.skipif(not (DOCS / "data" / "questions.json").exists(), reason="run scripts/build_site.py first")


@pytest.fixture(scope="module")
def site():
    return json.loads((DOCS / "data" / "questions.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(not all(db_path(db).exists() for db in ("flight_2", "wta_1")), reason="run scripts/open_dev.py first")
def test_the_website_is_what_the_runs_give_now(tmp_path):
    """Built again, every file is the same. The builder also stops if a number in the text of the page belongs to no run."""
    done = subprocess.run([sys.executable, ROOT / "scripts" / "build_site.py", "--out", tmp_path], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    built = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert built == {p.relative_to(DOCS) for folder in ("data", "db") for p in (DOCS / folder).iterdir()} | {(DOCS / "style.css").relative_to(DOCS)}
    assert [p for p in built if (tmp_path / p).read_bytes() != (DOCS / p).read_bytes()] == []


def by_id(run, file, key):
    return {row["id"]: row[key] for row in read_jsonl(ROOT / "runs" / run / file)}


def test_every_question_is_there_once_with_the_saved_verdicts(site):
    ids = [q["id"] for q in site["questions"]]
    assert len(ids) == len(set(ids)) == 1034
    assert {q["id"]: q["right"] for q in site["questions"]} == by_id(FINAL, "scores.jsonl", "correct")
    assert {q["id"]: q["original"]["right"] for q in site["questions"]} == by_id(ORIGINAL, "scores.jsonl", "correct")


def test_the_queries_shown_are_the_saved_ones(site):
    assert {q["id"]: q["attempts"][q["winner"]]["sql"] for q in site["questions"]} == by_id(FINAL, "predictions.jsonl", "pred_sql")
    assert {q["id"]: q["original"]["sql"] for q in site["questions"]} == by_id(ORIGINAL, "predictions.jsonl", "pred_sql")
    assert {q["id"]: len(q["attempts"]) for q in site["questions"]} == by_id(FINAL, "predictions.jsonl", "asked")


def test_what_the_page_says_about_the_vote(site):
    votes = {p["id"]: p for p in read_jsonl(ROOT / "runs" / VOTE / "predictions.jsonl")}
    compared = 0
    for q in site["questions"]:
        vote, shown = votes[q["id"]], q["attempts"][q["winner"]]
        assert q["agree"] == max(vote["groups"], default=0), q["id"]
        if shown["sql"] == vote["pred_sql"]:
            assert q["voted"] == (shown["status"] == "ok"), q["id"]
            continue
        copy = DOCS / "db" / f"{q['db']}.sqlite"
        path = copy if copy.exists() else db_path(q["db"])
        if path.exists():
            assert q["voted"] == same_result(execute(path, vote["pred_sql"]), execute(path, shown["sql"])), q["id"]
            compared += 1
    assert compared and 0 < sum(not q["voted"] for q in site["questions"]) < 100


def test_the_demo_shows_the_measured_shares():
    script = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    levels = json.loads(re.search(r"const LEVELS = (\[.+\]);", script)[1])
    counts = json.loads((ROOT / "analysis" / "step7" / "agreement.json").read_text(encoding="utf-8"))["dev"]
    assert [(name, start) for name, start, *_ in levels] == [("high", 1), ("medium", 0.8), ("low", 0)]
    assert {name: right for name, _, right, _ in levels} == {name: round(100 * c["right"] / c["questions"]) for name, c in counts.items()}


def test_wrong_and_lucky_answers_have_a_reason(site):
    lucky = {(r["id"], r["answer"]) for r in read_jsonl(ROOT / "analysis" / "step6" / "altered_labels.jsonl") if r["label"] == "luck"}
    for q in site["questions"]:
        by_luck = (q["id"], q["attempts"][q["winner"]]["sql"]) in lucky
        assert q["right"] or not by_luck
        assert ("why" in q) == (by_luck or not q["right"]) and (q.get("why") == "Right only by luck") == by_luck, q["id"]
        assert ("luck" in q["original"]) == ((q["id"], q["original"]["sql"]) in lucky) and (q["original"]["right"] or "luck" not in q["original"]), q["id"]


def test_chart_numbers_are_the_shares_of_right_answers(site):
    shares = {r["method"]: r for r in site["results"]}
    for run, method, model in ((ORIGINAL, "one", "original"), (FINAL, "first_9", "tuned")):
        verdicts = by_id(run, "scores.jsonl", "correct").values()
        value, low, high = shares[method][model]
        assert value == pytest.approx(100 * sum(verdicts) / len(verdicts)) and low < value < high


def test_every_database_can_be_loaded_or_has_all_results_saved(site):
    saved = json.loads((DOCS / "data" / "results_large.json").read_text(encoding="utf-8"))
    assert {q["db"] for q in site["questions"]} == set(site["databases"])
    for name, db in site["databases"].items():
        assert db["saved"] != (DOCS / "db" / f"{name}.sqlite").is_file()
    for q in site["questions"]:
        if site["databases"][q["db"]]["saved"]:
            assert all(sql in saved for sql in (q["gold"], q["original"]["sql"], q["attempts"][q["winner"]]["sql"]) if sql)


def test_the_tables_of_every_question_have_their_columns(site):
    for q in site["questions"]:
        tables = site["databases"][q["db"]]["tables"]
        assert sorted(q["tables"]) == sorted(tables), q["id"]  # the page looks the columns up by exactly this name


def test_addresses_are_relative_and_their_files_exist():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    script = (DOCS / "site.js").read_text(encoding="utf-8")
    worker = (DOCS / "worker.js").read_text(encoding="utf-8")
    asked = re.findall(r'(?:src|href)="([^"#]+)"', html) + re.findall(r'(?:fetch|Worker|importScripts)\("([^"]+)"', script + worker)
    local = [a for a in asked if not a.startswith(("https://", "data:"))]
    assert {"site.js", "style.css", "site.css", "worker.js", "vendor/sql-wasm.js", "data/questions.json", "data/results_large.json"} <= set(local)
    assert all((DOCS / a).is_file() for a in local) and (DOCS / "vendor" / "sql-wasm.wasm").is_file()
    assert not re.search(r"""(?:src|href)=["']/|["'`]/(?:data|db|vendor|static)/""", html + script + worker)
    assert (DOCS / ".nojekyll").exists()


@pytest.mark.parametrize("script", [DOCS / "site.js", ROOT / "app" / "static" / "app.js"], ids=["website", "demo"])
def test_data_is_never_inserted_as_html(script):
    code = re.sub(r"//.*", "", script.read_text(encoding="utf-8"))
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function", code)


def test_the_website_uses_the_style_of_the_demo():
    assert (DOCS / "style.css").read_bytes() == (ROOT / "app" / "static" / "style.css").read_bytes()

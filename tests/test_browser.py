"""The website and the page of the demo in a real browser. Contract in SPEC.md.

Playwright is not part of the project, so these tests are skipped without it. To run them, about 20 s:

uv run --no-sync --with playwright python -m pytest tests/test_browser.py -q -n 6

They use Edge, Chrome or Chromium. With BROWSER=firefox or BROWSER=webkit another one, after `playwright install firefox webkit`.
"""
import functools
import json
import os
import re
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from serving import load_server, running

from querylift.assistant import Assistant
from querylift.data import RAW, ROOT, load_split

playwright = pytest.importorskip("playwright.sync_api")
DOCS = ROOT / "docs"
SITE = json.loads((DOCS / "data" / "questions.json").read_text(encoding="utf-8"))
QUESTIONS = SITE["questions"]
ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
LARGE = next(q["id"] for q in QUESTIONS if q["db"] == "wta_1")  # its results are saved in the page


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        engine = os.environ.get("BROWSER", "chromium")
        for channel in ("msedge", "chrome", None) if engine == "chromium" else (None,):  # None: the one that `playwright install` gives
            try:
                found = getattr(p, engine).launch(channel=channel)
            except playwright.Error:
                continue
            yield found
            return found.close()
        pytest.skip("no browser")


@pytest.fixture(scope="module")
def website():
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=DOCS))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture
def new_page(browser):
    """Opens pages with the given settings. No script of a page may fail."""
    contexts = []

    def make(**settings):
        contexts.append(browser.new_context(**{"viewport": {"width": 1200, "height": 900}, **settings}))
        page = contexts[-1].new_page()
        page.on("pageerror", lambda error: make.errors.append(str(error)))
        return page

    make.errors = []
    yield make
    for context in contexts:
        context.close()
    assert not make.errors


def text(page, name):
    return page.evaluate("(id) => document.getElementById(id).textContent", name)


def finished(page):
    page.wait_for_function("!document.getElementById('table').textContent.startsWith('Running')", timeout=15_000)


def load(page, address):
    page.goto(address)
    page.wait_for_selector("#detail:not([hidden])")
    finished(page)
    return page


def run(page, sql, wait=True):
    page.fill("#sql", sql)
    page.click("#run")
    if wait:
        finished(page)
    return text(page, "table")


# ---------- the website ----------

def says(q):
    """What the page must say about a question, worked out again from the data."""
    original, n, names = q["original"], len(q["attempts"]), {name.lower() for name in q["tables"]}
    vote = f"In a vote of 9 answers, {'this result gets' if q['voted'] else 'another result wins with'} {q['agree']} vote{'s' if q['agree'] > 1 else ''}."
    return {
        "system": ["✓", "verdict"] if q["right"] else ["✗", "verdict bad"],
        "why": f"{q['why']}. {q['note']}" if "why" in q else "",
        "original": ["✓ right", "verdict"] if original["right"] else ["✗ wrong", "verdict bad"],
        "luck": original.get("luck", ""),
        "progress": ("The first answer found something. " if n == 1 else f"Asked {n} times, because earlier queries failed or found nothing. ") +
                    (vote if q["agree"] else "None of 9 answers runs."),
        "attempts": [[a["sql"] or "no SQL", i == q["winner"] and n > 1, bool(a.get("repaired"))] for i, a in enumerate(q["attempts"])],
        "used": sorted(names & set(q["used"])),
    }


@pytest.mark.parametrize("part", range(4))
def test_the_page_says_the_right_things_about_every_question(new_page, website, part):
    page = load(new_page(), website)
    seen = page.evaluate("""(part) => site.questions.filter((_, i) => i % 4 === part).map((q) => {
        const $ = (id) => document.getElementById(id);
        open(q);
        return {
            system: [$("verdict").textContent[0], $("verdict").firstChild.className],
            why: $("why").hidden ? "" : $("why").textContent,
            original: [$("original-verdict").textContent, $("original-verdict").className],
            luck: $("original-note").textContent.split("Right only by luck. ")[1] || "",
            progress: $("progress").textContent,
            attempts: [...$("attempt-list").children].map((a) => [a.querySelector("code").textContent, a.className === "agrees", a.textContent.includes("alias was corrected")]),
            used: [...$("tables").querySelectorAll(".tag")].map((tag) => tag.previousSibling.textContent.toLowerCase()).sort(),
        };
    })""", part)
    for q, mine in zip(QUESTIONS[part::4], seen, strict=True):
        assert mine == says(q), q["id"]


def test_the_filters_and_the_list(new_page, website):
    page = load(new_page(), website)
    kinds = {
        "": lambda q: True, "right": lambda q: q["right"], "wrong": lambda q: not q["right"], "lucky": lambda q: q["right"] and "why" in q,
        "fixed": lambda q: q["right"] and not q["original"]["right"], "broken": lambda q: not q["right"] and q["original"]["right"],
    }

    def check(want):
        seen = page.eval_on_selector_all("#list button", "(all) => all.map((b) => [b.dataset.id, b.firstChild.textContent, b.lastChild.textContent])")
        assert want and seen == [[q["id"], q["q"], "✓ right" if q["right"] else "✗ wrong"] for q in want[:200]]
        assert text(page, "matches").startswith(f"{len(want):,} question")

    assert set(page.eval_on_selector_all("#kind option", "(all) => all.map((o) => o.value)")) == set(kinds)
    for kind, belongs in kinds.items():
        page.select_option("#kind", kind)
        check([q for q in QUESTIONS if belongs(q)])
    page.select_option("#kind", "wrong"), page.select_option("#database", "world_1"), page.fill("#search", "WHAT  name")
    check([q for q in QUESTIONS if not q["right"] and q["db"] == "world_1" and "what" in q["q"].lower() and "name" in q["q"].lower()])


def test_the_buttons_run_the_right_query(new_page, website):
    q = next(q for q in QUESTIONS if q["id"] == "dev-00494")  # its three queries have three different results
    page = load(new_page(), f"{website}#{q['id']}")
    result = text(page, "table")
    gold, original = run(page, q["gold"]), run(page, q["original"]["sql"])
    assert len({result, gold, original}) == 3
    for button, title, want in (("gold", "Result of the reference query", gold), ("original", "Result of the original model's query", original)):
        page.click(f"#run-{button}")
        finished(page)
        assert (text(page, "result-heading"), text(page, "table")) == (title, want)


def test_the_chart_and_its_table_show_the_saved_scores(new_page, website):
    page = load(new_page(), website)
    seen = page.evaluate("""[...document.querySelectorAll("#chart .bar-row:not(.axis)")].map((row) => {
        const track = row.querySelector(".track").getBoundingClientRect(), number = (name) => Number(row.querySelector(name).textContent);
        const place = (name) => { const b = row.querySelector(name).getBoundingClientRect(); return 60 + 20 * (b.left + b.width / 2 - track.left) / track.width; };
        return [place(".dot.original"), place(".dot.tuned"), number(".value.left"), number(".value.right")];
    })""")
    for (a, b, left, right), r in zip(seen, SITE["results"], strict=True):
        assert (left, right) == (round(r["original"][0], 1), round(r["tuned"][0], 1))
        assert abs(a - r["original"][0]) < 0.1 and abs(b - r["tuned"][0]) < 0.1  # the dots stand where the scale says
    cells = page.eval_on_selector_all("#numbers tr:not(:first-child)", "(all) => all.map((row) => [...row.cells].slice(1).map((c) => c.textContent))")
    assert cells == [["{:.1f}% [{:.1f}, {:.1f}]".format(*r[model]) for model in ("original", "tuned")] for r in SITE["results"]]


@pytest.mark.parametrize("part", range(4))
def test_every_question_opens_and_shows_its_saved_result(new_page, website, part):
    """What a visitor does. 423 questions once did not open, while all tests of the data passed."""
    page = load(new_page(), website)
    wrong = page.evaluate("""async (part) => {
        const wrong = [], $ = (id) => document.getElementById(id);
        for (const q of site.questions.filter((_, i) => i % 4 === part)) {
            open(q);
            const real = Object.keys(site.databases[q.db].tables), cards = [...$("tables").children].map((c) => c.firstChild.firstChild.textContent);
            if ($("question").textContent !== q.q || cards.length !== real.length || cards.some((name) => !real.includes(name))) wrong.push([q.id, "tables"]);
            while ($("table").textContent.startsWith("Running")) await new Promise((next) => setTimeout(next, 1));
            const a = q.attempts[q.winner], seen = $("table").textContent, n = parseInt($("count").textContent.replaceAll(",", ""));
            if (a.status !== "ok" ? !seen.startsWith("This query does not run") : a.rows ? n !== a.rows : !seen.includes("finds nothing")) wrong.push([q.id, seen.slice(0, 60)]);
        }
        return wrong;
    }""", part)
    assert not wrong


def test_the_newest_query_counts(new_page, website):
    page = load(new_page(), website)
    run(page, ENDLESS, wait=False)
    page.wait_for_timeout(300)
    start = time.perf_counter()
    assert run(page, "SELECT 42").endswith("42") and time.perf_counter() - start < 3
    run(page, ENDLESS, wait=False)
    page.select_option("#database", "concert_singer")
    page.locator("#list button").nth(3).click()
    finished(page)
    assert "row" in text(page, "count") and text(page, "result-heading") == "Result"
    page.wait_for_timeout(5500)  # the limit of the query that was replaced
    assert "row" in text(page, "count")


def test_a_query_that_is_replaced_at_once(new_page, website):
    """The older one starts before the worker hears of the newer one."""
    page = load(new_page(), website)
    start = time.perf_counter()
    page.evaluate("""(endless) => { for (const sql of [endless, "SELECT 42"]) {
        document.getElementById("sql").value = sql;
        document.getElementById("run").click();
    } }""", ENDLESS)
    finished(page)
    assert text(page, "table").endswith("42") and time.perf_counter() - start < 3


def test_an_endless_query_is_stopped(new_page, website):
    page = load(new_page(), website)
    start = time.perf_counter()
    assert "longer than 5 seconds" in run(page, ENDLESS) and 4.5 < time.perf_counter() - start < 8
    assert "longer than 5 seconds" in text(page, "spoken")
    assert run(page, "SELECT 42").endswith("42")


def test_a_query_that_waits_for_its_file_never_starts_late(new_page, website):
    """The question that was chosen meanwhile has saved results, so nothing would stop the old query."""
    page, held = new_page(), []
    load(page, website)
    page.context.route("**/db/pets_1.sqlite", held.append)
    page.evaluate("open(site.questions.find((q) => q.db === 'pets_1'))")
    run(page, ENDLESS, wait=False)
    page.wait_for_timeout(300)
    page.evaluate("(id) => open(site.questions.find((q) => q.id === id))", LARGE)
    finished(page)
    for route in held:
        route.continue_()
    page.wait_for_timeout(500)
    start = time.perf_counter()
    page.evaluate("open(site.questions.find((q) => q.db === 'concert_singer'))")
    finished(page)
    assert "row" in text(page, "count") and time.perf_counter() - start < 3


def test_a_download_that_failed_for_an_older_query_is_repeated(new_page, website):
    page, held = new_page(), []
    load(page, website)
    page.context.route("**/db/pets_1.sqlite", held.append)
    page.evaluate("open(site.questions.find((q) => q.db === 'pets_1'))")
    page.wait_for_timeout(300)
    page.evaluate("open(site.questions.find((q) => q.db === 'concert_singer'))")
    held[0].abort()
    finished(page)
    page.context.unroute("**/db/pets_1.sqlite")
    page.evaluate("open(site.questions.find((q) => q.db === 'pets_1'))")
    finished(page)
    assert "row" in text(page, "count")


def test_own_queries(new_page, website):
    page = load(new_page(), website + "#dev-00000")  # concert_singer
    for sql, seen in (("SELECT 1; SELECT 2", "one statement"), ("SELECT 1; -- done", "1"), ("DELETE FROM singer", "readonly"), ("SELEC 1", "syntax error")):
        assert seen in run(page, sql), sql
    assert run(page, "SELECT count(*) FROM singer").endswith("6")
    assert text(page, "result-heading") == "Result of your query"
    page.click("#reset")
    finished(page)
    assert text(page, "result-heading") == "Result"


@pytest.mark.parametrize("file, address", [("worker.js", ""), ("*.wasm", ""), ("db/*.sqlite", ""), ("results_large.json", f"#{LARGE}")])
def test_a_file_that_does_not_load_is_loaded_again(new_page, website, file, address):
    page, blocked = new_page(), [True]
    page.context.route(f"**/{file}", lambda route: route.abort() if blocked[0] else route.continue_())
    load(page, website + address)
    assert "could not be loaded" in text(page, "table") and "could not be loaded" in text(page, "spoken")
    new_page.errors.clear()  # SQLite's own loader fails loudly without its file
    blocked[0] = False
    page.evaluate("open(shown)")
    finished(page)
    assert "row" in text(page, "count")


def test_address_back_focus_and_keyboard(new_page, website):
    page = load(new_page(), website + "#dev-99999")
    message = "There is no question “dev-99999”"
    assert message in text(page, "matches")
    page.evaluate("location.hash = '#dev-88888'")
    page.wait_for_function("document.getElementById('matches').textContent.includes('88888')")
    assert message not in text(page, "matches")
    page.evaluate("location.hash = '#dev-00042'")
    page.wait_for_function("shown.id === 'dev-00042'")
    assert text(page, "matches") == "1,034 questions, the first 200 are listed"
    page.locator("#list button").nth(7).click()
    assert page.evaluate("[shown.id, location.hash, document.activeElement.id]") == ["dev-00007", "#dev-00007", "question"]
    page.go_back()
    page.wait_for_function("shown.id === 'dev-00042'")
    page.locator("#list button").first.focus()
    for key in ("End", "Home", "ArrowDown", "ArrowDown", "ArrowUp", "Enter"):
        page.keyboard.press(key)
    assert page.evaluate("shown.id") == "dev-00001"
    assert page.evaluate("[...document.querySelectorAll('#list button')].filter((b) => b.tabIndex === 0).length") == 1


@pytest.mark.parametrize("width", [320, 390, 768, 1200])
def test_nothing_is_wider_than_the_screen(new_page, website, width):
    page = load(new_page(viewport={"width": width, "height": 800}), website + "#dev-00110")
    assert page.evaluate("document.documentElement.scrollWidth") <= width


def test_without_javascript_or_data(new_page, website):
    page = new_page(java_script_enabled=False)
    page.goto(website)
    assert "This page needs JavaScript" in page.inner_text("main")
    page = new_page()
    page.context.route("**/questions.json", lambda route: route.abort())
    page.goto(website)
    page.wait_for_function("document.getElementById('matches').textContent.includes('could not be loaded')")
    assert page.locator("#random").is_disabled()


# ---------- the demo, with a model that always gives the same kind of query ----------

@pytest.fixture(scope="module")
def demo():
    if not (RAW / "database" / "ship_1").exists():
        pytest.skip("run the data scripts first")
    server = load_server()
    assistant = Assistant(server.FakeGenerator(), None, list({e.db_id for e in load_split("val")}))
    with running(server.create_app(assistant, ("val",))) as port:
        yield f"http://127.0.0.1:{port}/"


def hold_slow_queries(page, fail=False):
    """The page gets the result of a query with the word SLOW only after release(), or then hears that it failed."""
    page.evaluate("""(fail) => {
        const real = window.fetch, waiting = new Promise((next) => { window.release = next; });
        window.fetch = async (url, options) => {
            const response = await real(url, options);
            if (options?.body?.includes("SLOW")) { await waiting; if (fail) throw new Error("LATE"); }
            return response;
        };
    }""", fail)


def release(page):
    page.evaluate("release()")
    page.wait_for_timeout(300)


def ask(page, address, database="ship_1", mode="vote"):
    page.goto(f"{address}?q=How+many+ships+are+there&mode={mode}" + (f"&db={database}" if database else ""))
    page.wait_for_function("document.getElementById('status').textContent.startsWith('Done')", timeout=20_000)
    return page


def test_demo_an_older_query_never_replaces_a_newer_one(new_page, demo):
    page = ask(new_page(), demo)
    hold_slow_queries(page)
    run(page, "SELECT 'SLOW'", wait=False)
    run(page, "SELECT 'newer'", wait=False)
    page.wait_for_function("document.getElementById('table').textContent.includes('newer')")
    release(page)
    assert "newer" in text(page, "table") and text(page, "confidence") == "Your own query"
    hold_slow_queries(page)
    run(page, "SELECT 'SLOW'", wait=False)
    page.fill("#question", "How many ships are there now?")
    page.click("#go")
    page.wait_for_function("document.getElementById('status').textContent.startsWith('Done')", timeout=20_000)
    release(page)
    assert "SLOW" not in text(page, "table") and "answers agree" in text(page, "confidence")


def test_demo_a_late_failure_of_an_older_query_is_not_shown(new_page, demo):
    page = ask(new_page(), demo)
    hold_slow_queries(page, fail=True)
    run(page, "SELECT 'SLOW'", wait=False)
    run(page, "SELECT 'newer'", wait=False)
    page.wait_for_function("document.getElementById('table').textContent.includes('newer')")
    release(page)
    assert "LATE" not in text(page, "status") and "newer" in text(page, "table")
    hold_slow_queries(page, fail=True)
    run(page, "SELECT 'SLOW'", wait=False)
    release(page)
    assert "LATE" in text(page, "status") and text(page, "table") == "No result."  # without a newer one it is shown


def test_demo_own_queries_go_to_the_database_of_the_last_question(new_page, demo):
    page = ask(new_page(), demo)
    page.select_option("#database", "swimming")
    page.fill("#question", "How many swimmers are there?")
    page.click("#go")
    page.wait_for_function("document.getElementById('found').textContent === 'swimming' && document.getElementById('status').textContent.startsWith('Done')", timeout=20_000)
    run(page, "SELECT count(*) FROM swimmer")
    assert text(page, "count") == "1 row" and text(page, "confidence") == "Your own query"


def test_demo_nothing_old_stays_while_a_query_runs(new_page, demo):
    page = ask(new_page(), demo)
    hold_slow_queries(page)
    run(page, "SELECT 'SLOW'", wait=False)
    assert text(page, "table") == "Running …" and text(page, "count") == text(page, "confidence") == text(page, "trust") == ""
    release(page)
    assert "SLOW" in text(page, "table") and text(page, "confidence") == "Your own query"


def test_demo_own_queries_that_are_refused_or_find_nothing(new_page, demo):
    page = ask(new_page(), demo)
    assert "DELETE is not allowed" in run(page, "DELETE FROM Ship")
    assert "finds nothing" in run(page, "SELECT * FROM Ship WHERE Name = 'no such ship'")
    assert "no such column" in run(page, "SELECT nowhere FROM Ship") and "no such column" in text(page, "spoken")


def test_demo_the_verdict_belongs_to_the_query_of_the_model(new_page, demo):
    page = ask(new_page(), demo)
    label, sentence, sql = text(page, "confidence"), text(page, "trust"), page.input_value("#sql")
    assert label == "5 of 5 answers agree" and re.fullmatch(r"In the final test, \d\d% of the answers were right when all agreed\.", sentence)
    assert page.get_attribute("#confidence", "class") == "high"
    run(page, "SELECT 1")
    assert text(page, "confidence") == "Your own query" and text(page, "trust") == "" and text(page, "spoken") == "1 row"
    run(page, sql)
    assert (text(page, "confidence"), text(page, "trust")) == (label, sentence)


def test_demo_says_that_the_shares_are_for_a_given_database(new_page, demo):
    page = ask(new_page(), demo, database=None)
    assert "where the database was always given" in text(page, "trust") and text(page, "found").startswith("Chose ")


def test_demo_an_answer_without_a_vote(new_page, demo):
    page = ask(new_page(), demo, mode="fast")
    assert text(page, "confidence") == text(page, "trust") == "" and text(page, "progress") == "The first answer found something"


@pytest.mark.parametrize("width", [320, 1200])
def test_demo_nothing_is_wider_than_the_screen(new_page, demo, width):
    page = ask(new_page(viewport={"width": width, "height": 800}), demo)
    assert page.evaluate("document.documentElement.scrollWidth") <= width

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
QUESTIONS = json.loads((DOCS / "data" / "questions.json").read_text(encoding="utf-8"))["questions"]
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


def hold_slow_queries(page):
    """The page gets the result of a query with the word SLOW only after release()."""
    page.evaluate("""() => {
        const real = window.fetch, waiting = new Promise((next) => { window.release = next; });
        window.fetch = async (url, options) => {
            const response = await real(url, options);
            if (options?.body?.includes("SLOW")) await waiting;
            return response;
        };
    }""")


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


def test_demo_the_verdict_belongs_to_the_query_of_the_model(new_page, demo):
    page = ask(new_page(), demo)
    label, sentence, sql = text(page, "confidence"), text(page, "trust"), page.input_value("#sql")
    assert re.fullmatch(r"\d of \d answers agree", label) and sentence.startswith("In the final test, ")
    run(page, "SELECT 1", wait=False)
    page.wait_for_function("document.getElementById('confidence').textContent === 'Your own query'")
    assert text(page, "trust") == "" and text(page, "spoken") == "1 row"
    run(page, sql, wait=False)
    page.wait_for_function("document.getElementById('confidence').textContent !== 'Your own query'")
    assert (text(page, "confidence"), text(page, "trust")) == (label, sentence)
    run(page, "SELECT nothing", wait=False)
    page.wait_for_function("document.getElementById('spoken').textContent.includes('does not run')")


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

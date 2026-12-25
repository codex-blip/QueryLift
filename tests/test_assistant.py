"""The demo's engine, with a scripted model. Needs the data, no GPU."""
import http.client
import json
import re
import socket
import struct
import sys
import threading
import time
import zlib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from serving import load_server, running

from querylift import correct
from querylift.assistant import VOTERS, Assistant, as_table
from querylift.data import RAW, ROOT, SPLITS, db_path, load_split
from querylift.executor import ExecResult, execute
from querylift.runs import read_jsonl

pytestmark = pytest.mark.skipif(not (RAW / "database" / "ship_1").exists(), reason="run the data scripts first")


class Scripted:
    """Gives the listed answers one after another and remembers the prompts."""
    answer_start = "SELECT"

    def __init__(self, answers):
        self.answers, self.prompts, self.modes = list(answers), [], []
        self.temperature, self.seed = 0.0, 0

    def generate(self, prompts):
        self.prompts += prompts
        self.modes.append((self.temperature, self.seed))
        return [SimpleNamespace(text=self.answers.pop(0))]


@pytest.fixture(scope="module")
def assistant():
    return Assistant(None, None, ["ship_1", "swimming", "musical"])


def ask(assistant, answers, **kw):
    assistant.generator = Scripted(answers)
    events = list(assistant.ask("How many ships are there?", kw.pop("db", "ship_1"), **kw))
    return events, events[-1], assistant.generator


ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
COUNT, NOTHING, BROKEN = " count(*) FROM Ship", " Name FROM Ship WHERE Name = 'x'", " nothing FROM Ship"


def test_a_clear_vote_stops_early(assistant):
    events, answer, model = ask(assistant, [COUNT] * 9)
    assert answer["type"] == "answer" and answer["asked"] == 5  # 5 of 9 cannot be overtaken or tied
    assert answer["agree"] == [0, 1, 2, 3, 4] and answer["result"]["rows"] == [[execute(db_path("ship_1"), "SELECT count(*) FROM Ship").rows[0][0]]]
    assert [e["type"] for e in events] == ["context", *["attempt"] * 3, "examples", *["attempt"] * 2, "answer"]


def test_all_voters_are_asked_in_the_measured_order(assistant):
    _, answer, model = ask(assistant, [BROKEN] * 9)
    assert answer["asked"] == 9 and answer["agree"] == [] and answer["result"]["status"] == "error"
    assert model.modes == [(0.0, 0)] * 5 + [(0.5, s) for s in (1, 2, 3, 4)] and len(VOTERS) == 9
    assert "Example questions" not in model.prompts[0] and "Example questions" in model.prompts[3]
    assert model.prompts[0] == model.prompts[5] == model.prompts[8]


@pytest.mark.parametrize("answers, asked, winner", [
    ([NOTHING] * 5 + [COUNT] + [NOTHING] * 3, 9, 5),  # five empty results lead, but one that finds something still wins
    ([NOTHING] * 8 + [COUNT], 9, 8),
    ([NOTHING] * 4 + [COUNT] * 5, 7, 4),  # 3 against 0 and two left; the empty results no longer count
    ([NOTHING] * 9, 9, 0),
])
def test_empty_results_never_decide_the_vote(assistant, answers, asked, winner):
    _, answer, _ = ask(assistant, answers)
    assert (answer["asked"], answer["winner"]) == (asked, winner)


def test_no_query_runs_twice(assistant, monkeypatch):
    ran = Counter()

    def count(path, sql, *limits):
        ran[sql] += 1
        return execute(path, sql, *limits)

    monkeypatch.setattr(correct, "execute", count)
    other = " max(Name) FROM Ship"
    for careful in (True, False):
        ran.clear()
        _, answer, _ = ask(assistant, [NOTHING, BROKEN, NOTHING, BROKEN, COUNT, other, COUNT, other, COUNT], careful=careful)
        assert answer["winner"] == 4 and set(ran.values()) == {1} and len(ran) == (4 if careful else 3)


def test_a_question_that_nobody_waits_for_blocks_nobody(assistant):
    assistant.generator = Scripted([BROKEN] * 9)
    abandoned = assistant.ask("How many ships are there?", "ship_1")
    assert [next(abandoned)["type"] for _ in range(3)] == ["context", "attempt", "attempt"]  # and then the page is closed
    assert not assistant.gpu.locked()
    done = []
    thread = threading.Thread(target=lambda: done.append(ask(assistant, [COUNT], careful=False)[1]), daemon=True)
    thread.start()
    thread.join(20)
    assert done and done[0]["type"] == "answer"


def test_questions_at_the_same_time_take_turns_at_the_gpu():
    """Never two calls of a model at once, and a random answer keeps its own seed. So the answers are the same as one by one."""
    pytest.importorskip("torch")  # the search needs it
    inside, most = [], []

    def work():
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.003)
        inside.pop()

    class Model:  # finds nothing, so that all 9 answers are asked for
        answer_start, temperature, seed = "SELECT", 0.0, 0

        def generate(self, prompts):
            work()
            return [SimpleNamespace(text=f" Name FROM Ship WHERE Name = '{self.temperature} {self.seed} {zlib.crc32(prompts[0].encode())}'")]

    class Search:
        def encode(self, texts, _size):
            work()
            return np.array([[zlib.crc32(f"{k} {t}".encode()) % 1000 - 500 for k in range(4)] for t in texts])

    assistant = Assistant(Model(), Search(), ["ship_1", "swimming"])

    def events(question):
        return [{k: v for k, v in e.items() if k != "seconds"} for e in assistant.ask(question, "ship_1")]

    questions = [f"How many ships are heavier than {n}?" for n in range(6)]
    alone = {q: events(q) for q in questions}
    assert max(most) == 1 and all(e[-1]["asked"] == 9 for e in alone.values())
    together = {}
    threads = [threading.Thread(target=lambda q=q: together.update({q: events(q)})) for q in questions]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert together == alone and max(most) == 1


def test_fast_mode_asks_again_only_if_nothing_is_found(assistant):
    events, answer, model = ask(assistant, [COUNT], careful=False)
    assert answer["asked"] == 1 and [e["type"] for e in events] == ["context", "attempt", "answer"]
    _, answer, model = ask(assistant, [BROKEN, NOTHING, COUNT], careful=False)
    assert answer["asked"] == 3 and answer["winner"] == 2
    _, answer, _ = ask(assistant, [BROKEN, NOTHING] + [BROKEN] * 7, careful=False)
    assert answer["asked"] == 9 and answer["winner"] == 1  # a query that runs is better than one that does not
    _, answer, _ = ask(assistant, [BROKEN] * 9, careful=False)
    assert answer["asked"] == 9 and answer["winner"] == 0 and answer["result"]["status"] == "error"


def test_the_database_is_found_by_the_question(assistant):
    assistant.generator = Scripted([COUNT])
    context = next(assistant.ask("Which captains command a ship of the Cutter class?"))
    assert context["database"] == "ship_1" and not context["given"] and context["found"][0] == "ship_1"
    assert sorted(t["rank"] for t in context["tables"]) == [1, 2]


@pytest.mark.parametrize("question, db", [("", "ship_1"), ("  \n", "ship_1"), ("x", "../ship_1"), ("x", "no_such_db")])
def test_bad_input_is_refused(assistant, question, db):
    with pytest.raises(ValueError):
        next(assistant.ask(question, db))


def test_examples_never_come_from_the_own_database(assistant):
    for db in ("ship_1", "swimming"):
        assert all(e.db_id != db for e in (*assistant.similar_examples("How many ships?", db), *assistant.random_examples("How many ships?", db)))


def test_every_value_fits_into_json():
    result = as_table(ExecResult("ok", [(b"\x00\xff", None, 2**60, 1.5, "a\udcffb", float("inf"), -float("inf"), "x" * 5000)] * 300, list("abcdefgh")))
    json.dumps(result, allow_nan=False)
    row = result["rows"][0]
    assert result["n_rows"] == 300 and len(result["rows"]) == 200 and row[:4] == ["<2 bytes>", None, str(2**60), 1.5]
    row[4].encode("utf-8")
    assert row[5:7] == ["inf", "-inf"] and len(row[7]) < 1100 and "5,000" in row[7]


# ---------- the demo is the system that was measured ----------
TUNED = "_ft-r16_all-11936"
MEASURED = {"careful": f"dev_votefound_9{TUNED}", "fast": f"dev_first_9{TUNED}"}


@pytest.fixture(scope="module")
def replay():
    """Gives the saved answers of the fine-tuned model to every tenth question of the final test, and to those with a close vote."""
    if not (SPLITS / "dev.jsonl").exists() or not (RAW / "database" / "tvshow").exists():
        pytest.skip("run scripts/open_dev.py first")
    voters = json.loads((ROOT / "runs" / MEASURED["careful"] / "config.json").read_text(encoding="utf-8"))["voters"]
    answers = [{p["id"]: p["answer"] for p in read_jsonl(ROOT / "runs" / v / "predictions.jsonl")} for v in voters]
    saved = {mode: {p["id"]: p for p in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")} for mode, run in MEASURED.items()}
    close = {i for i, p in saved["careful"].items() if p["winner"] >= 5}
    questions = [e for n, e in enumerate(load_split("dev")) if n % 10 == 0 or e.id in close]
    return Assistant(None, None, sorted({e.db_id for e in questions})), questions, answers, saved


@pytest.mark.parametrize("mode", MEASURED)
def test_the_demo_gives_the_answers_of_the_final_test(replay, mode):
    assistant, questions, answers, saved = replay
    assert len(questions) > 100
    for e in questions:
        assistant.generator = Scripted([re.sub(r"^SELECT", "", a[e.id]) for a in answers])
        *_, last = assistant.ask(e.question, e.db_id, careful=mode == "careful")
        want = saved[mode][e.id]
        assert (last["sql"], last["winner"]) == (want["pred_sql"], want["winner"]), e.id
        assert mode == "careful" or last["asked"] == want["asked"], e.id


@pytest.fixture(scope="module")
def client(assistant):
    testclient = pytest.importorskip("fastapi.testclient")
    return testclient.TestClient(load_server().create_app(assistant, ("val",)), base_url="http://127.0.0.1")


def test_server(client, assistant):
    assistant.generator = Scripted([COUNT])
    lines = client.post("/api/ask", json={"question": "How many ships?", "database": "ship_1", "careful": False}).text.splitlines()
    assert json.loads(lines[-1])["type"] == "answer"
    assert client.post("/api/ask", json={"question": "x", "database": "../x"}).status_code == 404
    assert client.post("/api/ask", json={"question": " "}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
    assert client.get("/").status_code == 200


@pytest.mark.parametrize("sql", ["DROP TABLE Ship", "DELETE FROM Ship", "PRAGMA table_info(Ship)", "ATTACH 'x.db' AS x"])
def test_server_only_reads(client, sql):
    assert client.post("/api/run", json={"sql": sql, "database": "ship_1"}).json()["status"] == "forbidden"
    assert client.post("/api/run", json={"sql": "SELECT count(*) FROM Ship", "database": "ship_1"}).json()["status"] == "ok"


def test_the_server_answers_only_to_its_own_name(client):
    assert client.get("/", headers={"Host": "evil.example:8000"}).status_code == 400
    assert client.get("/", headers={"Host": "localhost:8000"}).status_code == 200


def test_odd_queries_of_the_user(client):
    def run(sql, status=200):
        # json.dumps writes half a character as \\ud800, as a browser does
        response = client.post("/api/run", content=json.dumps({"sql": sql, "database": "ship_1"}), headers={"Content-Type": "application/json"})
        assert response.status_code == status
        return response.json()

    assert run("SELECT 9e999, -9e999")["rows"] == [["inf", "-inf"]]
    many = run("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 50000) SELECT x FROM c")
    assert many["truncated"] and many["n_rows"] == 10_000 and len(many["rows"]) == 200
    assert run("")["status"] == "empty_query"
    run("SELECT '\ud800'", 422), run("x" * 5001, 422)


def test_a_long_query_of_the_user_is_stopped(client, monkeypatch):
    server = sys.modules["server"]
    assert server.TIMEOUT_S == 5  # the page says so
    monkeypatch.setattr(server, "TIMEOUT_S", 0.3)
    begun = time.perf_counter()
    assert client.post("/api/run", json={"sql": ENDLESS, "database": "ship_1"}).json()["status"] == "timeout"
    assert time.perf_counter() - begun < 3


def test_broken_connections_do_not_stop_the_server(client):
    """With the usual event loop of Windows, two of them at a busy moment are enough: the server never accepts a connection again."""
    async def app(scope, receive, send):
        if scope.get("path") == "/busy":
            time.sleep(0.3)  # stops the event loop, so that the broken connections wait for it
        await client.app(scope, receive, send)

    def get(path):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", path)
        status = connection.getresponse().status
        connection.close()
        return status

    with running(app) as port:
        busy = threading.Thread(target=get, args=("/busy",))
        busy.start()
        time.sleep(0.1)
        connections = [socket.create_connection(("127.0.0.1", port)) for _ in range(5)]
        for c in connections:  # closing it now breaks it off instead of saying goodbye
            c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0))
        for c in connections:
            c.close()
        busy.join()
        assert get("/") == 200


def test_a_closed_page_does_not_block_the_server(client, assistant):
    """With a real server, because the test client always reads to the end."""
    class Slow(Scripted):
        def generate(self, prompts):
            time.sleep(0.2)
            return super().generate(prompts)

    with running(client.app) as port:
        assistant.generator = Slow([BROKEN] * 100)

        def ask_server(**kw):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            connection.request("POST", "/api/ask", json.dumps({"question": "How many ships?", "database": "ship_1", **kw}), {"Content-Type": "application/json"})
            return connection, connection.getresponse()

        for _ in range(3):
            connection, response = ask_server()
            assert json.loads(response.readline())["type"] == "context" and json.loads(response.readline())["type"] == "attempt"
            response.close(), connection.close()  # the page is closed while the model writes
        connection, response = ask_server(careful=False)
        lines = response.read().splitlines()
        assert json.loads(lines[-1])["type"] == "answer"
        connection.close()


def test_a_crash_reaches_the_page(client, assistant):
    assistant.generator = Scripted([])  # no answer left: IndexError
    lines = client.post("/api/ask", json={"question": "How many ships?", "database": "ship_1"}).text.splitlines()
    assert json.loads(lines[-1])["type"] == "failed"

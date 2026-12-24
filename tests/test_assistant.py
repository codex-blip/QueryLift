"""The demo's engine, with a scripted model. Needs the data, no GPU."""
import json
from types import SimpleNamespace

import pytest

from querylift.assistant import VOTERS, Assistant, as_table, decided
from querylift.correct import vote
from querylift.data import RAW, ROOT, db_path
from querylift.executor import ExecResult, execute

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


def test_empty_results_lose_against_a_result(assistant):
    _, answer, _ = ask(assistant, [NOTHING, NOTHING, NOTHING, COUNT, NOTHING, NOTHING, NOTHING, NOTHING, NOTHING])
    assert answer["winner"] in (0, 3)
    if answer["asked"] > 3:
        assert answer["winner"] == 3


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
    result = as_table(ExecResult("ok", [(b"\x00\xff", None, 2**60, 1.5, "a\udcffb")] * 300, list("abcde")))
    json.dumps(result)
    assert result["n_rows"] == 300 and len(result["rows"]) == 200 and result["rows"][0][:4] == ["<2 bytes>", None, str(2**60), 1.5]
    result["rows"][0][4].encode("utf-8")


def test_decided():
    assert decided([5], 5, 9) and decided([1], 1, 1)
    assert not decided([4], 4, 9) and decided([5, 1], 6, 9) and not decided([4, 2], 7, 9) and not decided([], 9, 10)


@pytest.fixture(scope="module")
def client(assistant):
    testclient = pytest.importorskip("fastapi.testclient")
    import importlib.util
    spec = importlib.util.spec_from_file_location("server", ROOT / "app" / "server.py")
    server = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["server"] = server
    spec.loader.exec_module(server)
    return testclient.TestClient(server.create_app(assistant, ("val",)))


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


def test_a_crash_reaches_the_page(client, assistant):
    assistant.generator = Scripted([])  # no answer left: IndexError
    lines = client.post("/api/ask", json={"question": "How many ships?", "database": "ship_1"}).text.splitlines()
    assert json.loads(lines[-1])["type"] == "failed"

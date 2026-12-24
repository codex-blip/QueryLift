"""Self-correction and voting, written from the section `querylift.correct` of SPEC.md."""
import copy
import re
import sqlite3
import time

import pytest

from querylift import correct
from querylift.correct import choose_attempt, feedback, is_empty, needs_retry, repair, repair_aliases, vote
from querylift.executor import ExecResult, execute

COLUMNS = {"singer": {"id", "name", "age"}, "concert": {"id", "singer_id", "year", "venue"},
           "band": {"band_id", "name", "home town"}}
JOIN = "FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.singer_id"
ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
TOO_LONG = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100001) SELECT x FROM c"
WRITES = ["DELETE FROM singer", "DROP TABLE singer", "INSERT INTO singer VALUES (9, 'x', 1)", "CREATE TABLE z (a)",
          "UPDATE singer SET age = 0", "SELECT 1; DELETE FROM singer"]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("correct") / "db.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INT);
        CREATE TABLE concert (id INTEGER PRIMARY KEY, singer_id INT, year INT, venue TEXT);
        CREATE TABLE band (band_id INT, name TEXT, "home town" TEXT);
        INSERT INTO singer VALUES (1, 'Ann', 30), (2, 'Bob', 40), (3, 'Cy', 40), (4, 'Di', NULL);
        INSERT INTO concert VALUES (1, 1, 2020, 'Hall'), (2, 1, 2021, 'Park'), (3, 2, 2021, 'Hall');
        INSERT INTO band VALUES (1, 'Zed', 'Oslo');
    """)
    conn.close()
    return path


@pytest.fixture
def short_limit(monkeypatch):
    monkeypatch.setattr(correct, "TIMEOUT_S", 0.3)


def ok(*rows, columns=("a",)):
    return ExecResult("ok", list(rows), list(columns), False, None, 1.0)


def failed(status="error", error="no such column: x"):
    return ExecResult(status, [], [], False, error, 1.0)


FAILURES = [failed(), failed("timeout", "too slow"), failed("forbidden", "not allowed"), failed("empty_query", "no SQL")]


def norm(sql):
    """Ignore case, spacing, quotes around names and how a comma join is written: the contract does not fix them."""
    return re.sub(r'[\s"`;]+', "", re.sub(r"(?i)\s+cross\s+join\s+", ", ", sql)).lower()


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def hint(db, sql, kind="hint"):
    return feedback(kind, db, sql, execute(db, sql))


# Rule 2

@pytest.mark.parametrize("result, expected", [
    (ok(), True), (ok((None,)), True), (ok((None, None), (None, None), columns="ab"), True),
    (ok((0,)), False), (ok((0.0,)), False), (ok(("",)), False), (ok((b"",)), False), (ok(("NULL",)), False),
    (ok((None, 0), columns="ab"), False), (ok((None,), (1,)), False),
    *[(result, False) for result in FAILURES],
])
def test_is_empty(result, expected):
    assert is_empty(result) is expected


# Rule 3

@pytest.mark.parametrize("trigger, on_failure, on_empty, on_rows", [
    ("invalid", True, False, False), ("empty", True, True, False), ("all", True, True, True)])
def test_needs_retry(trigger, on_failure, on_empty, on_rows):
    assert [needs_retry(trigger, r) for r in FAILURES] == [on_failure] * 4
    assert [needs_retry(trigger, r) for r in (ok(), ok((None,)))] == [on_empty] * 2
    assert [needs_retry(trigger, r) for r in (ok((0,)), ok((1,)))] == [on_rows] * 2


@pytest.mark.parametrize("trigger", ["", "Invalid", "none", None])
@pytest.mark.parametrize("result", [ok((1,)), ok(), failed()], ids=["rows", "empty", "error"])
def test_unknown_trigger(trigger, result):
    with pytest.raises(ValueError):
        needs_retry(trigger, result)


# Rule 4

def test_blind_says_the_same_whatever_happened(db):
    texts = {feedback("blind", db, sql, result) for sql, result in [
        ("SELECT x", failed()), ("SELECT 1", ok((1,))), ("SELECT 1", ok()), (None, FAILURES[3]), ("SELECT 1", FAILURES[1])]}
    assert len(texts) == 1 and texts.pop().strip()


@pytest.mark.parametrize("kind", ["", "Error", "rows", None])
@pytest.mark.parametrize("result", [ok((1,)), ok(), *FAILURES])
def test_unknown_kind(db, kind, result):
    with pytest.raises(ValueError):
        feedback(kind, db, "SELECT 1", result)


@pytest.mark.parametrize("kind", ["error", "hint"])
@pytest.mark.parametrize("sql", ["SELECT nme FROM singer", 'SELECT T1."nme" FROM singer AS T1', "SELECT * FROM singers",
                                 "SELECT FROM", "SELECT foo(1)", "SELECT id FROM singer JOIN concert", "SELECT 'a"])
def test_message_of_sqlite_is_passed_on(db, kind, sql):
    result = execute(db, sql)
    assert result.status == "error"
    assert result.error in feedback(kind, db, sql, result)


def test_error_does_not_give_the_hint_away(db):
    assert not {"singer", "band"} & words(hint(db, "SELECT T1.name FROM concert AS T1", "error"))


@pytest.mark.parametrize("sql", [
    f"SELECT T2.name {JOIN}", f"SELECT t2.NAME {JOIN}", f'SELECT "T2"."name" {JOIN}', f"SELECT T2.[name] {JOIN}",
    "SELECT concert.name FROM concert", "SELECT T2.name FROM concert T2",
    "SELECT id FROM singer WHERE id IN (SELECT T2.name FROM concert AS T2)",
])
def test_hint_for_a_column_of_another_table(db, sql):
    text = hint(db, sql)
    assert {"singer", "band"} <= words(text)  # the tables that have it
    assert {"concert", "singer_id", "year", "venue"} <= words(text)  # the table of the alias and its columns


@pytest.mark.parametrize("sql", ["SELECT venue FROM singer", "SELECT VENUE FROM singer"])
def test_hint_without_an_alias(db, sql):
    assert "concert" in words(hint(db, sql))


def test_hint_reads_through_the_string_literal_suffix(db):
    sql = 'SELECT T1."venue" FROM singer AS T1'
    assert "concert" in words(hint(db, sql))
    suffixed = failed(error='no such column: "venue" - should this be a string literal in single-quotes?')
    assert "concert" in words(feedback("hint", db, 'SELECT "venue" FROM singer', suffixed))


def test_hint_for_a_column_with_a_space(db):
    assert "band" in words(hint(db, 'SELECT T1."home town" FROM singer AS T1'))


def test_hint_when_no_table_has_the_column(db):
    text = hint(db, "SELECT T1.salary FROM singer AS T1")
    assert {"singer", "id", "name", "age"} <= words(text)
    assert len(text) > len(hint(db, "SELECT T1.salary FROM singer AS T1", "error"))
    assert not {"concert", "band"} & words(text)


def test_hint_uses_the_alias_of_the_right_query(db):
    text = hint(db, "SELECT T1.venue FROM singer AS T1 WHERE T1.id IN (SELECT T1.singer_id FROM concert AS T1)")
    assert "age" in words(text)  # T1 stands for singer where venue is missing


def test_hint_does_not_take_a_with_name_for_the_table(db):
    text = hint(db, "WITH singer AS (SELECT id FROM concert) SELECT T1.name FROM singer AS T1")
    assert "age" not in words(text)  # T1 stands for the WITH query, which has only id


def test_hint_for_a_missing_table_lists_all_tables(db):
    assert {"singer", "concert", "band"} <= words(hint(db, "SELECT * FROM singers"))


@pytest.mark.parametrize("sql", ["SELECT T9.name FROM singer AS T1", "WITH c AS (SELECT id FROM singer) SELECT c.name FROM c",
                                 "SELECT s.name FROM (SELECT id FROM singer) AS s", "SELECT a.b.c FROM singer"])
def test_hint_survives_an_alias_that_is_no_table(db, sql):
    result = execute(db, sql)
    assert result.error in feedback("hint", db, sql, result)


@pytest.mark.parametrize("kind", ["error", "hint"])
def test_every_outcome_has_its_own_text(db, kind):
    results = [failed(error="near x"), FAILURES[1], ok(), ok((1,))]
    assert len({feedback(kind, db, "SELECT 1", r) for r in results}) == 4
    assert feedback(kind, db, "SELECT 1", ok((None,))).strip()
    for sql in (None, "", ";"):
        assert feedback(kind, db, sql, execute(db, sql)).strip()
    assert feedback(kind, db, "DROP TABLE singer", execute(db, "DROP TABLE singer")).strip()


@pytest.mark.parametrize("kind", ["error", "hint"])
def test_rows_are_shown_shortened(db, kind):
    rows = [("x" * 41, 501), ("y" * 40, 502), ("é'", None), ("fourth", 504), ("fifth", 505)]
    text = feedback(kind, db, "SELECT 1", ok(*rows, columns=("first col", "total")))
    assert "5" in words(text)
    for part in ("first col", "total", "x" * 39, "y" * 40, "501", "502", "é"):
        assert part in text
    for part in ("x" * 41, "fourth", "504", "fifth"):
        assert part not in text


# Rule 5

@pytest.mark.parametrize("results, expected", [
    ([ok((1,))], 0), ([failed()], 0), ([ok()], 0),
    ([ok((1,)), ok((2,))], 1), ([ok((1,)), failed()], 0), ([ok((1,)), ok()], 0), ([ok((1,)), ok((None,))], 0),
    ([failed(), ok((0,)), ok(), failed()], 1),
    ([failed(), ok(), ok((None,)), failed()], 1),
    ([failed(), failed(), failed("timeout", "slow")], 2),
])
def test_choose_attempt(results, expected):
    assert choose_attempt(results) == expected
    assert choose_attempt(tuple(results)) == expected


# Rule 6

@pytest.mark.parametrize("sql, expected", [
    (f"SELECT T2.name {JOIN}", f"SELECT T1.name {JOIN}"),
    (f"SELECT T2.name, T1.year {JOIN}", f"SELECT T1.name, T2.year {JOIN}"),
    (f"SELECT count(*) {JOIN} WHERE T1.venue = 'T1.venue' GROUP BY T2.age HAVING max(T1.year) > 1 ORDER BY T2.name",
     f"SELECT count(*) {JOIN} WHERE T2.venue = 'T1.venue' GROUP BY T1.age HAVING max(T2.year) > 1 ORDER BY T1.name"),
    (f"SELECT t2.NAME {JOIN}", f"SELECT T1.NAME {JOIN}"),
    (f'SELECT "T2"."name" {JOIN}', f"SELECT T1.name {JOIN}"),
    ("SELECT concert.name FROM singer JOIN concert ON singer.id = concert.singer_id",
     "SELECT singer.name FROM singer JOIN concert ON singer.id = concert.singer_id"),
    ("SELECT T2.name FROM singer AS T1, concert AS T2", "SELECT T1.name FROM singer AS T1, concert AS T2"),
    ("SELECT T2.name FROM Singer AS T1, CONCERT AS T2", "SELECT T1.name FROM Singer AS T1, CONCERT AS T2"),
    ("SELECT T1.`home town` FROM singer AS T1, band AS T2", "SELECT T2.`home town` FROM singer AS T1, band AS T2"),
    # the same aliases mean other tables in the subquery
    ("SELECT T1.year FROM singer AS T1, concert AS T2 WHERE T1.id IN (SELECT T1.year FROM concert AS T1, singer AS T2)",
     "SELECT T2.year FROM singer AS T1, concert AS T2 WHERE T1.id IN (SELECT T1.year FROM concert AS T1, singer AS T2)"),
    (f"SELECT id FROM band WHERE name IN (SELECT T2.age {JOIN})", f"SELECT id FROM band WHERE name IN (SELECT T1.age {JOIN})"),
    (f"SELECT T2.name {JOIN} UNION SELECT T2.name FROM concert AS T1, singer AS T2",
     f"SELECT T1.name {JOIN} UNION SELECT T2.name FROM concert AS T1, singer AS T2"),
    (f"WITH c AS (SELECT T2.name {JOIN}) SELECT * FROM c", f"WITH c AS (SELECT T1.name {JOIN}) SELECT * FROM c"),
    # the join stays, the rest is repaired
    ("SELECT T2.name FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id",
     "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id"),
    # a self-join does not matter while only one other table has the column
    ("SELECT T1.venue FROM singer AS T1, singer AS T2, concert AS T3", "SELECT T3.venue FROM singer AS T1, singer AS T2, concert AS T3"),
])
def test_repair_aliases(sql, expected):
    assert norm(repair_aliases(sql, COLUMNS)) == norm(expected)


@pytest.mark.parametrize("sql", [
    f"SELECT T1.name {JOIN}",  # nothing wrong
    f"SELECT T2.salary {JOIN}",  # nobody has it
    f"SELECT T2.* {JOIN}",
    f"SELECT name {JOIN}",
    f"SELECT 'T2.name' {JOIN}",
    f"SELECT T9.name {JOIN}",  # an unknown alias has no table
    "SELECT T2.name FROM singer AS T1, concert AS T2, band AS T3",  # two tables have it
    "SELECT T3.name FROM singer AS T1, singer AS T2, concert AS T3",  # the same table twice
    "SELECT T1.id FROM singer AS T1 JOIN concert AS T2 ON T1.singer_id = T2.singer_id",  # a side of a.x = b.x
    "SELECT T1.id FROM singer AS T1, concert AS T2 WHERE T2.singer_id = T1.singer_id",
    "SELECT T1.name FROM singer AS T1 WHERE T1.id IN (SELECT T2.age FROM concert AS T2)",  # another FROM clause
    "SELECT T1.venue FROM singer AS T1 WHERE T1.id IN (SELECT T2.singer_id FROM concert AS T2)",
    "WITH singer AS (SELECT id, venue FROM concert) SELECT T1.venue FROM singer AS T1, concert AS T2",  # not the table singer
    "SELECT T1.venue FROM (SELECT venue FROM concert) AS T1, concert AS T2",
    "SELECT FROM WHERE", "SELECT (", "", "not sql at all",
])
def test_repair_aliases_changes_nothing(sql):
    assert repair_aliases(sql, COLUMNS) is None


@pytest.mark.parametrize("alias", ['"my singer"', '"order"', "[select]"])
def test_repair_aliases_quotes_the_new_alias(db, alias):
    sql = f"SELECT T2.name FROM singer AS {alias}, concert AS T2 WHERE T2.id = 3 AND {alias}.id = 2"
    assert execute(db, repair_aliases(sql, COLUMNS)).rows == [("Bob",)]


def test_repair_aliases_in_a_subquery_that_refers_to_the_outer_query():
    sql = "SELECT T1.id FROM singer AS T1, concert AS T2 WHERE EXISTS (SELECT 1 FROM band AS T3 WHERE T3.name = {}.venue)"
    fixed = repair_aliases(sql.format("T1"), COLUMNS)
    assert fixed is None or norm(fixed) == norm(sql.format("T2"))


def test_repair_aliases_does_not_reach_another_table_with_the_same_alias():
    """The outer T2 has venue, but inside the subquery T2 is another concert."""
    assert repair_aliases("SELECT T1.id FROM singer AS T1, concert AS T2 WHERE EXISTS "
                          "(SELECT 1 FROM concert AS T2 WHERE T2.year = 2020 AND T1.venue = 'Park')", COLUMNS) is None


def test_repair_aliases_survives_deep_nesting():
    assert repair_aliases("SELECT " + "(" * 5000 + "1" + ")" * 5000, COLUMNS) is None


def test_repair_aliases_leaves_the_columns_alone():
    columns = copy.deepcopy(COLUMNS)
    repair_aliases(f"SELECT T2.name {JOIN}", columns)
    assert columns == COLUMNS


@pytest.mark.parametrize("sql, rows", [
    (f"SELECT T2.name {JOIN} ORDER BY T1.year, T1.name", [("Ann",), ("Ann",), ("Bob",)]),
    (f"SELECT T2.name {JOIN} WHERE T1.venue = 'Park';", [("Ann",)]),
    ('SELECT T1."home town" FROM singer AS T1 JOIN band AS T2 ON T1.id = T2.band_id', [("Oslo",)]),
    (f"SELECT T2.name {JOIN} WHERE T1.year = 1900", []),  # an empty result runs too
])
def test_repair_gives_a_query_that_runs(db, sql, rows):
    assert execute(db, sql).status == "error"
    result = execute(db, repair(db, sql))
    assert (result.status, result.rows) == ("ok", rows)


@pytest.mark.parametrize("rest", [
    "T1.age / 7, T1.age * 1.0 / 7, T1.age % 7", "ifnull(T1.age, 0), iif(T1.age > 30, 'x', 'y'), T1.age IS NOT NULL",
    "substr(T1.name, 1, 2) || '-' || upper(T1.name), length(T1.name), instr(T1.name, 'n')",
    "strftime('%Y', '2020-05-06'), date('2020-01-31', '+1 month'), julianday('2020-01-02') - julianday('2020-01-01')",
    "CAST(T1.age AS TEXT), CAST('12abc' AS INTEGER), round(T1.age / 7.0, 2), typeof(T1.age)",
    "T1.name LIKE 'a%', T1.name GLOB 'A*', T1.age BETWEEN 1 AND 30, T1.name = \"Ann\", T1.age == 30, T1.age <> 30",
    "max(T1.age, 35), abs(-T1.age), (SELECT count(DISTINCT age) FROM singer), (SELECT group_concat(name, '+') FROM singer)",
    "(SELECT name FROM singer ORDER BY age LIMIT 1, 2), row_number() OVER (ORDER BY T1.id DESC)",
])
def test_repair_keeps_the_meaning_of_the_rest(db, rest):
    sql = f"SELECT {{}}.name, {rest} {JOIN} ORDER BY T2.id"
    result = execute(db, repair(db, sql.format("T2")))
    assert result.status == "ok"
    assert result.rows == execute(db, sql.format("T1")).rows


def test_repair_leaves_a_view_alone(tmp_path):
    path = tmp_path / "view.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""CREATE TABLE singer (id INT, name TEXT); CREATE TABLE concert (id INT, venue TEXT);
        CREATE VIEW place AS SELECT 'Garden' AS venue;
        INSERT INTO singer VALUES (1, 'Ann'); INSERT INTO concert VALUES (1, 'Hall');""")
    conn.close()
    sql = "SELECT T1.venue, {}.name FROM place AS T1, concert AS T2, singer AS T3"
    assert execute(path, sql.format("T3")).rows == [("Garden", "Ann")]
    result = execute(path, repair(path, sql.format("T2")))
    assert result.status == "error" or result.rows == [("Garden", "Ann")]


@pytest.mark.parametrize("sql", [
    None, "", ";", "-- nothing", "SELECT (",
    f"SELECT T1.name {JOIN}",  # runs already
    f"SELECT T2.name, T2.salary {JOIN}",  # still fails after the repair
    f"SELECT T2.name {JOIN}; DROP TABLE singer",
    "WITH singer AS (SELECT id, venue FROM concert) SELECT T1.venue FROM singer AS T1, concert AS T2",
    *WRITES,
])
def test_repair_keeps_the_query(db, sql):
    before = db.read_bytes()
    assert repair(db, sql) == sql
    assert db.read_bytes() == before


def test_repair_stops_in_time(db, short_limit):
    start = time.perf_counter()
    assert repair(db, ENDLESS) == ENDLESS
    # rejected first, endless once repaired
    slow = ENDLESS.replace("SELECT count(*) FROM c", f"SELECT T2.name, (SELECT count(*) FROM c) {JOIN}")
    assert repair(db, slow) == slow
    assert time.perf_counter() - start < 5


# Rule 7

@pytest.mark.parametrize("candidates, expected", [
    ([], (0, [])),
    ([None, "", "SELECT nope", "DROP TABLE singer"], (0, [])),
    (["SELECT 1"], (0, [1])),
    ([None, "SELECT nope", "SELECT 1"], (2, [1])),
    (["SELECT 1", "SELECT 2", "SELECT 2"], (1, [2, 1])),
    (["SELECT 1", "SELECT 1", "SELECT 1"], (0, [3])),  # the same text votes every time
    (["SELECT 1", "SELECT 2", "SELECT 2", "SELECT 1"], (0, [2, 2])),  # a tie: began first
    (["SELECT 3", "SELECT 1", "SELECT 2", "SELECT 2", "SELECT 1"], (1, [2, 2, 1])),
    (["SELECT nope", "SELECT nope", "SELECT nope", "SELECT 1"], (3, [1])),  # errors form no group
    (["SELECT 1", "SELECT 1.0", "SELECT '1'"], (0, [2, 1])),
    (["SELECT NULL", "SELECT 0", "SELECT ''"], (0, [1, 1, 1])),
    (["SELECT 0.3", "SELECT 0.1 + 0.2"], (0, [2])),
    (["SELECT id, name FROM singer", "SELECT name AS n, id FROM singer"], (0, [2])),
    (["SELECT 1", "SELECT 1, 1"], (0, [1, 1])),
    (["SELECT age FROM singer", "SELECT DISTINCT age FROM singer"], (0, [1, 1])),  # duplicates count
    (["SELECT 5", "SELECT id FROM singer WHERE id > 9", "SELECT age FROM singer WHERE id > 9"], (1, [2, 1])),  # no rows
    (["SELECT id FROM singer WHERE id > 9", "SELECT id, age FROM singer WHERE id > 9"], (0, [1, 1])),
])
def test_vote(db, candidates, expected):
    assert vote(db, candidates) == expected
    assert vote(db, tuple(candidates)) == expected


UP, DOWN, ANY = ("SELECT id FROM singer ORDER BY id", "SELECT id FROM singer ORDER BY id DESC", "SELECT id FROM singer")


@pytest.mark.parametrize("candidates, sizes", [
    ([UP, DOWN], [1, 1]), ([UP, ANY], [2]), ([ANY, DOWN], [2]), ([DOWN, ANY], [2]),
    ([UP, "SELECT T.id FROM singer AS T order\nby T.id ASC"], [2]),
    ([UP, f"SELECT * FROM ({DOWN})"], [2]),  # not a top-level ORDER BY
])
def test_vote_row_order(db, candidates, sizes):
    assert vote(db, candidates) == (0, sizes)


def test_vote_ignores_slow_and_cut_off_queries(db, short_limit):
    start = time.perf_counter()
    assert vote(db, [ENDLESS, ENDLESS, "SELECT 1"]) == (2, [1])
    assert vote(db, [ENDLESS]) == (0, [])
    assert time.perf_counter() - start < 5


def test_vote_ignores_results_that_are_cut_off(db):
    result = execute(db, TOO_LONG)
    assert result.status == "ok" and result.truncated
    assert vote(db, [TOO_LONG, TOO_LONG, "SELECT 1"]) == (2, [1])


def test_vote_changes_nothing(db):
    before = db.read_bytes()
    assert vote(db, [*WRITES, "SELECT 1"]) == (len(WRITES), [1])
    assert db.read_bytes() == before


@pytest.mark.parametrize("candidates, expected", [
    (["SELECT 1", "SELECT 2"], (0, 1)),
    (["SELECT x", None, "SELECT 0", "SELECT 2"], (2, 3)),  # 0 is a result
    (["SELECT x", "SELECT 1 WHERE 0", "SELECT NULL", "SELECT y"], (1, 4)),  # nothing is found: the first that runs
    (["SELECT x", "DELETE FROM t", ""], (0, 3)),
])
def test_first_that_finds(tmp_path, candidates, expected):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a INT)")
    conn.commit()
    conn.close()
    assert correct.first_that_finds(path, candidates) == expected


def test_empty_results_vote_only_among_themselves(tmp_path):
    path = tmp_path / "x.sqlite"
    sqlite3.connect(path).execute("CREATE TABLE t (a INT)").connection.close()
    nothing = ["SELECT a FROM t", "SELECT 1 WHERE 0", "SELECT 2 WHERE 0"]
    assert vote(path, [*nothing, "SELECT 5"]) == (0, [3, 1])
    assert vote(path, [*nothing, "SELECT 5"], found_first=True) == (3, [1])
    assert vote(path, nothing, found_first=True) == (0, [3])

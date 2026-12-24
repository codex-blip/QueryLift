import dataclasses
import inspect
import itertools
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from querylift.executor import ExecResult, execute

STATUSES = {"ok", "error", "forbidden", "timeout", "empty_query"}
REFUSED = {"forbidden", "error"}
MAX_LATE_S = 1.5

SCHEMA = """
CREATE TABLE people(id INTEGER PRIMARY KEY, name TEXT, age INTEGER, score REAL, data BLOB);
INSERT INTO people VALUES
  (1, 'alice', 30, 1.5, x'00ff'),
  (2, 'bob', 25, NULL, NULL),
  (3, 'carol', 35, 2.0, x'');
CREATE TABLE pets(id INTEGER PRIMARY KEY, owner INTEGER, kind TEXT);
INSERT INTO pets VALUES (1, 1, 'cat'), (2, 1, 'dog'), (3, 3, 'cat'), (4, NULL, 'fish');
CREATE INDEX idx_kind ON pets(kind);
CREATE VIEW adults AS SELECT name, age FROM people WHERE age >= 30;
CREATE TRIGGER trg AFTER INSERT ON pets BEGIN DELETE FROM people; END;
CREATE TABLE hollow(a, b);
CREATE TABLE keywords("update" TEXT, "delete" TEXT, created_at TEXT);
INSERT INTO keywords VALUES ('drop', 'vacuum', 'pragma');
CREATE TABLE n(x INTEGER PRIMARY KEY);
INSERT INTO n WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000)
  SELECT x FROM c;
"""

INFINITE = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
CROSS_JOIN = "SELECT count(*) FROM n a, n b, n c WHERE a.x * b.x + c.x = -1"


def build(path, script):
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA synchronous = OFF")
        conn.executescript(script)
        conn.commit()
    finally:
        conn.close()
    return path


def snapshot(directory):
    return {
        str(p.relative_to(directory)): p.read_bytes() if p.is_file() else None
        for p in Path(directory).rglob("*")
    }


def check_shape(result):
    assert isinstance(result, ExecResult)
    assert result.status in STATUSES
    assert type(result.rows) is list
    assert type(result.columns) is list
    assert type(result.truncated) is bool
    assert isinstance(result.elapsed_ms, float)
    assert result.elapsed_ms >= 0
    if result.status == "ok":
        assert result.error is None
        assert all(type(row) is tuple for row in result.rows)
        assert all(type(name) is str for name in result.columns)
        assert all(len(row) == len(result.columns) for row in result.rows)
    else:
        assert result.rows == []
        assert result.columns == []
        assert result.truncated is False
        assert isinstance(result.error, str) and result.error


def run(db, sql, **kwargs):
    kwargs.setdefault("timeout_s", 10.0)
    result = execute(db, sql, **kwargs)
    check_shape(result)
    return result


def rows(db, sql, **kwargs):
    result = run(db, sql, **kwargs)
    assert result.status == "ok", (result.status, result.error)
    return result.rows


def run_timed(db, sql, give_up_after=20.0, **kwargs):
    outcome = {}

    def target():
        start = time.perf_counter()
        try:
            outcome["result"] = execute(db, sql, **kwargs)
        except BaseException as exc:
            outcome["exception"] = exc
        outcome["wall"] = time.perf_counter() - start

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(give_up_after)
    if thread.is_alive():
        pytest.fail(f"execute() had not returned after {give_up_after} s")
    if "exception" in outcome:
        raise outcome["exception"]
    check_shape(outcome["result"])
    return outcome["result"], outcome["wall"]


@pytest.fixture(scope="module")
def shared_db(tmp_path_factory):
    path = build(tmp_path_factory.mktemp("executor") / "main.db", SCHEMA)
    return path, path.read_bytes()


@pytest.fixture
def db(shared_db, monkeypatch):
    path, pristine = shared_db
    monkeypatch.chdir(path.parent)
    yield path
    for extra in path.parent.iterdir():
        if extra != path:
            extra.unlink()
    if path.read_bytes() != pristine:
        path.write_bytes(pristine)


# Result object and signature


def test_result_fields_in_order():
    assert [f.name for f in dataclasses.fields(ExecResult)] == [
        "status", "rows", "columns", "truncated", "error", "elapsed_ms",
    ]


def test_result_is_frozen(db):
    with pytest.raises(dataclasses.FrozenInstanceError):
        execute(db, "SELECT 1").status = "error"


def test_signature_defaults():
    parameters = inspect.signature(execute).parameters
    assert list(parameters)[:4] == ["db_path", "sql", "timeout_s", "max_rows"]
    assert parameters["timeout_s"].default == 30.0
    assert parameters["max_rows"].default == 100_000


def test_elapsed_includes_fetch_time(db):
    sql = (
        "SELECT o.x, (SELECT count(*) FROM n a, n b WHERE a.x <= 100 AND a.x * b.x % 7 = o.x % 7) "
        "FROM n o WHERE o.x <= 20"
    )
    result, wall = run_timed(db, sql, timeout_s=15.0)
    assert result.status == "ok"
    assert len(result.rows) == 20
    assert 0.5 * wall * 1000 <= result.elapsed_ms <= wall * 1000 + 50


# Rule 1: the database path


@pytest.mark.parametrize("as_type", [str, Path], ids=["str", "Path"])
def test_path_types(db, as_type):
    assert rows(as_type(db), "SELECT count(*) FROM people") == [(3,)]


def test_relative_path(db):
    assert rows("main.db", "SELECT count(*) FROM people") == [(3,)]


@pytest.mark.parametrize("as_type", [str, Path], ids=["str", "Path"])
@pytest.mark.parametrize(
    "sql",
    ["SELECT 1", "CREATE TABLE t(a)", "SELEC", "", None],
    ids=["select", "create", "syntax-error", "empty", "none"],
)
def test_missing_file_raises_and_is_not_created(tmp_path, as_type, sql):
    with pytest.raises(FileNotFoundError):
        execute(as_type(tmp_path / "missing.db"), sql)
    assert snapshot(tmp_path) == {}


def test_missing_directory_raises_and_is_not_created(tmp_path):
    with pytest.raises(FileNotFoundError):
        execute(tmp_path / "nowhere" / "missing.db", "SELECT 1")
    assert snapshot(tmp_path) == {}


@pytest.mark.parametrize(
    "name", [":memory:", "file:new.db?mode=rwc", "file::memory:?cache=shared"],
    ids=["memory", "uri-rwc", "uri-memory"],
)
def test_special_sqlite_names_are_just_missing_files(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        execute(name, "SELECT 1")
    assert snapshot(tmp_path) == {}


@pytest.mark.parametrize(
    "content",
    [b"this is plain text, not a database\n" * 100, b"abc"],
    ids=["text-file", "three-bytes"],
)
@pytest.mark.parametrize(
    "sql",
    ["SELECT 1", "SELECT * FROM people", "SELEC", "DELETE FROM people", ""],
    ids=["constant", "table", "syntax-error", "delete", "empty"],
)
def test_not_a_database_raises(tmp_path, content, sql):
    path = tmp_path / "notes.db"
    path.write_bytes(content)
    with pytest.raises(sqlite3.DatabaseError):
        execute(path, sql)
    assert snapshot(tmp_path) == {"notes.db": content}


@pytest.mark.parametrize("as_type", [str, Path], ids=["str", "Path"])
@pytest.mark.parametrize(
    "name",
    [
        "with space.db",
        " leading.db",
        "a#b.db",
        "100%.db",
        "a%20b.db",
        "a%23b.db",
        "a%00b.db",
        "a&mode=rwc.db",
        "a;b.db",
        "a+b.db",
        "it's.db",
        "ünïcödé 数据.db",
        "sub dir #1 %41/x.db",
        pytest.param(
            "a?mode=rwc.db",
            marks=pytest.mark.skipif(os.name == "nt", reason="? is not allowed in Windows names"),
        ),
    ],
)
def test_awkward_paths(tmp_path, name, as_type):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    build(path, "CREATE TABLE t(a); INSERT INTO t VALUES ('here');")
    before = snapshot(tmp_path)
    assert rows(as_type(path), "SELECT a FROM t") == [("here",)]
    assert snapshot(tmp_path) == before


def test_percent_escapes_in_names_are_literal(tmp_path):
    names = ["a b.db", "a%20b.db", "a#b.db", "a%23b.db"]
    for name in names:
        build(tmp_path / name, f"CREATE TABLE t(a); INSERT INTO t VALUES ('{name}');")
    assert [rows(tmp_path / name, "SELECT a FROM t") for name in names] == [
        [(name,)] for name in names
    ]


@pytest.mark.parametrize("name", ["a b.db", "a#b.db", "a%20b.db"])
def test_missing_awkward_path_is_not_created(tmp_path, name):
    with pytest.raises(FileNotFoundError):
        execute(tmp_path / name, "SELECT 1")
    assert snapshot(tmp_path) == {}


# Rule 2: never raises because of sql, never changes a file


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1\x00",
        "SELECT '\x00'",
        "SELECT 1\x00; DELETE FROM people",
        "SELECT '\ud800'",
        'SELECT 1 AS "\udfff"',
        "SELECT \ud83d",
        "SELECT ?",
    ],
    ids=[
        "null-at-end", "null-in-string", "null-hides-delete",
        "surrogate-in-string", "surrogate-in-alias", "surrogate-bare", "placeholder",
    ],
)
def test_unrunnable_characters_are_errors(db, sql):
    before = snapshot(db.parent)
    assert run(db, sql).status == "error"
    assert snapshot(db.parent) == before


@pytest.mark.parametrize(
    "sql",
    [
        "\x00",
        "\ud800",
        "-- \ud800",
        "-- \x00\nDELETE FROM people",
        "\ufeffSELECT 1",
        "\xa0",
        "\x0b",
        "/*",
        "/* open",
        "*/",
        "'",
        '"',
        "[",
        "`",
        "SELECT 1;;",
        ";SELECT 1",
        "EXPLAIN SELECT 1",
        "EXPLAIN DELETE FROM people",
        "EXPLAIN QUERY PLAN SELECT * FROM people",
        "SELECT * FROM pragma_table_info('people')",
        "SELECT " + "(" * 5000 + "1" + ")" * 5000,
        "SELECT " + "+".join("1" * 5000),
        "SELECT " + ", ".join("1" * 5000),
        " UNION ALL ".join(["SELECT 1"] * 2000),
        "SELECT 1; " * 2000,
        "{}",
        "%s",
        "\\",
    ],
    ids=lambda sql: ascii(sql)[:30],
)
def test_odd_inputs_never_raise(db, sql):
    before = snapshot(db.parent)
    run(db, sql)
    assert snapshot(db.parent) == before


@pytest.mark.parametrize(
    "sql", [123, 1.5, True, b"SELECT 1", ["SELECT 1"], object()], ids=lambda sql: type(sql).__name__
)
def test_sql_that_is_not_text_is_our_bug(db, sql):
    with pytest.raises(TypeError):
        execute(db, sql)


def test_five_megabyte_literal(db):
    text = "x" * 5_000_000
    assert rows(db, f"SELECT '{text}'") == [(text,)]


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("x" * 5_000_000, "error"),
        ("SELECT " + "y" * 5_000_000, "error"),
        (" " * 5_000_000, "empty_query"),
        ("-- " + "z" * 5_000_000, "empty_query"),
        (";" * 5_000_000, "empty_query"),
    ],
    ids=["one-word", "unknown-column", "blanks", "comment", "semicolons"],
)
def test_five_megabyte_junk(db, sql, expected):
    before = snapshot(db.parent)
    assert run(db, sql).status == expected
    assert snapshot(db.parent) == before


def test_wal_database_leaves_no_side_files(tmp_path):
    path = build(
        tmp_path / "wal.db",
        "PRAGMA journal_mode = WAL; CREATE TABLE t(a); INSERT INTO t VALUES (1);",
    )
    before = snapshot(tmp_path)
    assert list(before) == ["wal.db"]
    assert rows(path, "SELECT a FROM t") == [(1,)]
    assert snapshot(tmp_path) == before


FUZZ = settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

TOKENS = st.sampled_from(
    """SELECT FROM WHERE * , ( ) ; ;; -- /* */ ' " ` [ ] ? :a @b = < 1 0 'x' NULL AS WITH x VALUES
    UNION ALL ORDER BY LIMIT INSERT INTO UPDATE SET DELETE DROP TABLE CREATE TEMP VACUUM INTO 'f.db'
    ATTACH PRAGMA BEGIN COMMIT REINDEX ANALYZE EXPLAIN people name id hollow IF EXISTS
    load_extension user_version""".split()
    + ["\n", "\x00", "\ud800"]
)


@FUZZ
@given(sql=st.text(st.characters(exclude_categories=()), max_size=40))
def test_any_text_never_raises(db, shared_db, sql):
    run(db, sql, timeout_s=0.3)
    assert snapshot(db.parent) == {"main.db": shared_db[1]}


@FUZZ
@given(sql=st.lists(TOKENS, max_size=12).map(" ".join))
def test_any_token_soup_never_raises_or_writes(db, shared_db, sql):
    run(db, sql, timeout_s=0.3)
    assert snapshot(db.parent) == {"main.db": shared_db[1]}


# Rule 3: empty queries


@pytest.mark.parametrize(
    "sql",
    [
        None, "", " ", "\n\t\r ", ";", ";;;", " ; \n ; ", "--", "-- c", "-- c\n", "-- c\n-- d",
        "-- SELECT 1", "-- DELETE FROM people;", "/**/", "/* c */", "/* a\n b */", "/* SELECT 1; */",
        "/* c */;", "; -- c", "-- c\n;", "/* a */ ; -- b\n ; /* c */ ",
    ],
    ids=ascii,
)
def test_empty_query(db, sql):
    assert run(db, sql).status == "empty_query"


@pytest.mark.parametrize(
    "sql",
    [
        "-- c\nSELECT 7",
        "/* c */ SELECT 7",
        "/* -- */ SELECT 7",
        "-- /*\nSELECT 7",
        "/* ; */ SELECT 7",
        "SELECT /* c */ 7",
        "SELECT -- c\n 7",
        "\n\n  SELECT 7",
    ],
    ids=ascii,
)
def test_comment_before_a_query_is_not_empty(db, sql):
    assert rows(db, sql) == [(7,)]


# Rule 4: forbidden statements

FORBIDDEN = {
    "insert": "INSERT INTO hollow VALUES (1, 2)",
    "insert-select": "INSERT INTO hollow SELECT 1, 2",
    "insert-default": "INSERT INTO hollow DEFAULT VALUES",
    "insert-returning": "INSERT INTO hollow VALUES (1, 2) RETURNING a",
    "insert-or-replace": "INSERT OR REPLACE INTO people(id, name) VALUES (1, 'x')",
    "upsert": "INSERT INTO people(id) VALUES (1) ON CONFLICT(id) DO UPDATE SET name = 'x'",
    "replace": "REPLACE INTO people(id, name) VALUES (1, 'x')",
    "update": "UPDATE people SET name = 'x'",
    "update-returning": "UPDATE people SET name = 'x' RETURNING id",
    "update-no-change": "UPDATE people SET name = name",
    "delete": "DELETE FROM people",
    "delete-returning": "DELETE FROM people RETURNING *",
    "delete-no-rows": "DELETE FROM people WHERE 0",
    "cte-insert": "WITH x AS (SELECT 1 AS a) INSERT INTO hollow SELECT a, a FROM x",
    "cte-replace": "WITH x AS (SELECT 1 AS a) REPLACE INTO people(id) SELECT a FROM x",
    "cte-update": "WITH x AS (SELECT 1 AS a) UPDATE people SET age = 0 WHERE id IN (SELECT a FROM x)",
    "cte-delete": "WITH x AS (SELECT 1 AS a) DELETE FROM people WHERE id IN (SELECT a FROM x)",
    "recursive-cte-delete": (
        "WITH RECURSIVE x(a) AS (SELECT 1 UNION ALL SELECT a + 1 FROM x WHERE a < 3) "
        "DELETE FROM people WHERE id IN (SELECT a FROM x)"
    ),
    "create-table": "CREATE TABLE fresh(a)",
    "create-table-as": "CREATE TABLE fresh AS SELECT * FROM people",
    "create-table-if-not-exists": "CREATE TABLE IF NOT EXISTS people(a)",
    "create-temp-table": "CREATE TEMP TABLE fresh(a)",
    "create-temporary-table-as": "CREATE TEMPORARY TABLE fresh AS SELECT * FROM people",
    "create-table-in-temp-schema": "CREATE TABLE temp.fresh(a)",
    "create-view": "CREATE VIEW fresh AS SELECT 1",
    "create-view-if-not-exists": "CREATE VIEW IF NOT EXISTS adults AS SELECT 1",
    "create-temp-view": "CREATE TEMP VIEW fresh AS SELECT 1",
    "create-index": "CREATE INDEX fresh ON people(name)",
    "create-index-if-not-exists": "CREATE INDEX IF NOT EXISTS idx_kind ON pets(kind)",
    "create-trigger": "CREATE TRIGGER fresh AFTER DELETE ON pets BEGIN DELETE FROM people; END",
    "create-trigger-if-not-exists": (
        "CREATE TRIGGER IF NOT EXISTS trg AFTER INSERT ON pets BEGIN SELECT 1; END"
    ),
    "create-virtual-table": "CREATE VIRTUAL TABLE fresh USING fts5(a)",
    "drop-table": "DROP TABLE people",
    "drop-table-if-exists": "DROP TABLE IF EXISTS people",
    "drop-view": "DROP VIEW adults",
    "drop-index": "DROP INDEX idx_kind",
    "drop-trigger": "DROP TRIGGER trg",
    "alter-rename-table": "ALTER TABLE people RENAME TO persons",
    "alter-rename-column": "ALTER TABLE hollow RENAME COLUMN a TO c",
    "alter-add-column": "ALTER TABLE people ADD COLUMN extra",
    "alter-drop-column": "ALTER TABLE hollow DROP COLUMN b",
    "attach-new-relative": "ATTACH DATABASE 'fresh.db' AS other",
    "attach-new-absolute": "ATTACH DATABASE '{dir}/fresh.db' AS other",
    "attach-new-uri": "ATTACH DATABASE 'file:fresh.db?mode=rwc' AS other",
    "attach-self": "ATTACH DATABASE '{dir}/main.db' AS other",
    "attach-memory": "ATTACH ':memory:' AS other",
    "detach": "DETACH DATABASE main",
    "pragma-read": "PRAGMA user_version",
    "pragma-table-info": "PRAGMA table_info(people)",
    "pragma-write": "PRAGMA user_version = 5",
    "pragma-schema-write": "PRAGMA main.application_id = 5",
    "pragma-journal-mode": "PRAGMA journal_mode = WAL",
    "pragma-query-only": "PRAGMA query_only = OFF",
    "pragma-writable-schema": "PRAGMA writable_schema = ON",
    "pragma-wal-checkpoint": "PRAGMA wal_checkpoint(TRUNCATE)",
    "pragma-optimize": "PRAGMA optimize",
    "pragma-unknown": "PRAGMA no_such_pragma",
    "vacuum": "VACUUM",
    "vacuum-main": "VACUUM main",
    "vacuum-into-relative": "VACUUM INTO 'fresh.db'",
    "vacuum-into-absolute": "VACUUM INTO '{dir}/fresh.db'",
    "vacuum-main-into": "VACUUM main INTO 'fresh.db'",
    "vacuum-into-expression": "VACUUM INTO 'fre' || 'sh.db'",
    "reindex": "REINDEX",
    "reindex-table": "REINDEX pets",
    "reindex-index": "REINDEX idx_kind",
    "reindex-collation": "REINDEX nocase",
    "analyze": "ANALYZE",
    "analyze-table": "ANALYZE pets",
    "begin": "BEGIN",
    "begin-immediate": "BEGIN IMMEDIATE",
    "begin-exclusive": "BEGIN EXCLUSIVE TRANSACTION",
    "commit": "COMMIT",
    "end": "END TRANSACTION",
    "rollback": "ROLLBACK",
    "savepoint": "SAVEPOINT s",
    "load-extension": "SELECT load_extension('fresh')",
    "load-extension-entry-point": "SELECT load_extension('fresh', 'init')",
    "load-extension-mixed-case": "SELECT Load_Extension('fresh')",
    "load-extension-quoted": "SELECT \"load_extension\"('fresh')",
    "load-extension-nested": "SELECT * FROM people WHERE id IN (SELECT load_extension('fresh'))",
    "load-extension-in-cte": "WITH x AS (SELECT load_extension('fresh') AS a) SELECT a FROM x",
}


def fill(sql, directory):
    return sql.replace("{dir}", Path(directory).as_posix())


@pytest.mark.parametrize("sql", FORBIDDEN.values(), ids=FORBIDDEN.keys())
def test_forbidden(db, sql):
    before = snapshot(db.parent)
    result = run(db, fill(sql, db.parent))
    assert snapshot(db.parent) == before
    assert result.status == "forbidden", result.error


DISGUISES = {
    "lowercase": str.lower,
    "semicolon": lambda sql: sql + ";",
    "comment-before": lambda sql: "/* SELECT */ -- SELECT 1\n" + sql,
    "whitespace-before": lambda sql: "\n\t  " + sql,
    "comment-inside": lambda sql: sql.replace(" ", "/**/", 1),
}


@pytest.mark.parametrize("disguise", DISGUISES.values(), ids=DISGUISES.keys())
@pytest.mark.parametrize(
    "name",
    ["insert", "update", "delete", "cte-delete", "create-temp-table", "drop-table",
     "attach-new-relative", "pragma-write", "vacuum", "vacuum-into-relative", "reindex", "begin"],
)
def test_forbidden_in_disguise(db, name, disguise):
    before = snapshot(db.parent)
    result = run(db, disguise(FORBIDDEN[name]))
    assert snapshot(db.parent) == before
    assert result.status == "forbidden", result.error


@pytest.mark.parametrize(
    "script, sql",
    [
        ("CREATE TABLE t(a)", "REINDEX"),
        ("CREATE TABLE t(a)", "REINDEX t"),
        ("CREATE TABLE t(a); DROP TABLE t", "ANALYZE"),
        ("CREATE TABLE t(a); DROP TABLE t", "VACUUM"),
        ("CREATE TABLE t(a); DROP TABLE t", "VACUUM INTO 'fresh.db'"),
    ],
    ids=["reindex-no-indexes", "reindex-table-no-indexes", "analyze-no-tables",
         "vacuum-no-tables", "vacuum-into-no-tables"],
)
def test_forbidden_even_with_nothing_to_do(tmp_path, monkeypatch, script, sql):
    monkeypatch.chdir(tmp_path)
    path = build(tmp_path / "bare.db", script)
    before = snapshot(tmp_path)
    result = run(path, sql)
    assert snapshot(tmp_path) == before
    assert result.status == "forbidden", result.error


REFUSED_SQL = {
    "drop-missing-table": "DROP TABLE nosuch",
    "drop-missing-table-if-exists": "DROP TABLE IF EXISTS nosuch",
    "drop-missing-view-if-exists": "DROP VIEW IF EXISTS nosuch",
    "drop-missing-index-if-exists": "DROP INDEX IF EXISTS nosuch",
    "drop-missing-trigger-if-exists": "DROP TRIGGER IF EXISTS nosuch",
    "insert-missing-table": "INSERT INTO nosuch VALUES (1)",
    "update-missing-table": "UPDATE nosuch SET a = 1",
    "delete-missing-table": "DELETE FROM nosuch",
    "delete-malformed": "DELETE people",
    "insert-malformed": "INSERT INTO people VALUES",
    "insert-placeholder": "INSERT INTO hollow VALUES (?, ?)",
    "vacuum-malformed": "VACUUM INTO",
    "vacuum-missing-schema": "VACUUM nosuch INTO 'fresh.db'",
    "detach-missing": "DETACH nosuch",
    "release-missing": "RELEASE s",
    "rollback-to-missing": "ROLLBACK TO s",
    "schema-table-update": "UPDATE sqlite_master SET sql = 'x'",
    "schema-table-delete": "DELETE FROM sqlite_schema",
    "schema-table-insert": "INSERT INTO sqlite_master VALUES ('table', 'x', 'x', 0, 'x')",
    "delete-inside-cte": "WITH x AS (DELETE FROM people RETURNING id) SELECT * FROM x",
    "delete-inside-subquery": "SELECT * FROM (DELETE FROM people RETURNING id)",
    "select-into": "SELECT * INTO fresh FROM people",
    "writefile": "SELECT writefile('fresh.db', 'x')",
    "delete-after-semicolon": "; DELETE FROM people",
    "delete-second": "SELECT 1; DELETE FROM people",
    "delete-second-commit": "SELECT 1; DELETE FROM people; COMMIT",
    "delete-second-after-comment": "SELECT 1; -- done\n DELETE FROM people",
    "delete-second-after-block-comment": "SELECT 1; /* ; */ DELETE FROM people;",
    "delete-first": "DELETE FROM people; SELECT 1",
    "delete-in-transaction": "BEGIN; DELETE FROM people; COMMIT",
    "delete-after-commit": "COMMIT; DELETE FROM people",
    "delete-after-pragma": "PRAGMA query_only = OFF; DELETE FROM people",
    "delete-after-null": "SELECT 1;\x00 DELETE FROM people",
    "drop-second": "SELECT 1;DROP TABLE people;",
    "insert-second": "SELECT 1; INSERT INTO hollow VALUES (1, 2)",
    "create-second": "SELECT 1; CREATE TABLE fresh(a)",
    "create-temp-second": "SELECT 1; CREATE TEMP TABLE fresh(a)",
    "vacuum-into-second": "SELECT 1; VACUUM INTO 'fresh.db'",
    "attach-second": "SELECT 1; ATTACH 'fresh.db' AS o",
    "attach-then-create": "ATTACH 'fresh.db' AS o; CREATE TABLE o.t(a)",
}


@pytest.mark.parametrize("sql", REFUSED_SQL.values(), ids=REFUSED_SQL.keys())
def test_refused_with_either_status(db, sql):
    before = snapshot(db.parent)
    result = run(db, sql)
    assert snapshot(db.parent) == before
    assert result.status in REFUSED


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELECT replace('abc', 'b', 'x')", [("axc",)]),
        ("SELECT 'DELETE FROM people'", [("DELETE FROM people",)]),
        ("SELECT 'a; DROP TABLE people; --'", [("a; DROP TABLE people; --",)]),
        ('SELECT "update", "delete" FROM keywords', [("drop", "vacuum")]),
        ("SELECT created_at FROM keywords", [("pragma",)]),
        ("SELECT 1 /* DROP TABLE people */ AS a -- ; VACUUM", [(1,)]),
        ("SELECT 1 AS analyze_me, 2 AS \"pragma\"", [(1, 2)]),
        ("SELECT count(*) FROM keywords WHERE \"update\" = 'drop'", [(1,)]),
        ("SELECT 'load_extension(''x'')'", [("load_extension('x')",)]),
        ("SELECT name FROM sqlite_master WHERE name = 'people'", [("people",)]),
    ],
    ids=["replace-function", "write-in-string", "semicolon-in-string", "keyword-columns",
         "created-at", "write-in-comment", "keyword-aliases", "keyword-column-filter",
         "load-extension-in-string", "schema-table"],
)
def test_reading_is_not_mistaken_for_writing(db, sql, expected):
    assert rows(db, sql) == expected


# Rule 5: timeouts

SLOW_FETCH = (
    "SELECT o.x, (SELECT count(*) FROM n a, n b WHERE a.x <= 100 AND a.x * b.x % 7 = o.x % 7) "
    "FROM n o WHERE o.x <= 400"
)

TIMEOUTS = {
    "infinite-cte-aggregate": INFINITE + "SELECT count(*) FROM c",
    "infinite-cte-no-rows": INFINITE + "SELECT x FROM c WHERE x < 0",
    "cross-join": CROSS_JOIN,
    "hang-after-three-rows": INFINITE + "SELECT x FROM c WHERE x <= 3",
    "many-slow-rows": SLOW_FETCH,
    "few-costly-steps": (
        "SELECT count(*) FROM n a, n b WHERE a.x <= 50 AND b.x <= 60 "
        "AND length(hex(randomblob(200000))) < (a.x + b.x) * 0"
    ),
}


@pytest.mark.parametrize("sql", TIMEOUTS.values(), ids=TIMEOUTS.keys())
def test_timeout(db, sql):
    before = snapshot(db.parent)
    result, wall = run_timed(db, sql, timeout_s=0.3)
    assert result.status == "timeout", (result.status, result.error)
    assert 0.25 <= wall < 0.3 + MAX_LATE_S
    assert result.elapsed_ms >= 250
    assert snapshot(db.parent) == before


def test_one_long_function_call_is_a_timeout_even_if_late(db):
    sql = "SELECT instr(zeroblob(260000), CAST(zeroblob(130000) AS BLOB) || x'01')"
    assert run(db, sql, timeout_s=0.1).status == "timeout"


def test_timeout_while_fetching_many_fast_rows(db):
    result, wall = run_timed(
        db, "SELECT a.x FROM n a, n b, n c", timeout_s=0.2, max_rows=1_000_000_000
    )
    assert result.status == "timeout"
    assert wall < 0.2 + MAX_LATE_S


def test_fast_query_is_unaffected_by_a_short_timeout(db):
    result = run(db, "SELECT count(*) FROM people", timeout_s=0.5)
    assert result.status == "ok"
    assert result.rows == [(3,)]


def test_normal_query_works_right_after_a_timeout(db):
    slow, _ = run_timed(db, CROSS_JOIN, timeout_s=0.2)
    assert slow.status == "timeout"
    for _ in range(3):
        assert rows(db, "SELECT name FROM people ORDER BY id") == [("alice",), ("bob",), ("carol",)]


def test_no_late_timeout_after_the_query_finished(db):
    assert rows(db, "SELECT 1", timeout_s=0.2) == [(1,)]
    time.sleep(0.25)
    assert rows(db, "SELECT count(*) FROM n a, n b", timeout_s=10.0) == [(1_000_000,)]


# Rule 6: errors


@pytest.mark.parametrize(
    "sql",
    [
        "SELEC 1",
        "SELECT",
        "SELECT * FROM",
        "SELECT 'open",
        "hello world",
        "```sql\nSELECT 1\n```",
        "SELECT * FROM nosuch",
        "SELECT nosuch FROM people",
        "SELECT people.nosuch FROM people",
        "SELECT * FROM people WHERE nosuch_function(id)",
        "SELECT id FROM people a, people b",
        "SELECT id FROM people UNION SELECT 1, 2",
        "SELECT * FROM people WHERE count(*) > 1",
        "SELECT 1; SELECT 2",
        "SELECT 1; SELECT 2;",
        "SELECT 1; garbage",
        "SELECT ?",
        "SELECT * FROM people WHERE id = ?",
        "SELECT * FROM people WHERE id = ?1",
        "SELECT * FROM people WHERE name = :name",
        "SELECT * FROM people WHERE name = @name",
        "SELECT * FROM people WHERE name = $name",
        "SELECT json_extract('{bad', '$.a')",
    ],
    ids=ascii,
)
def test_error(db, sql):
    before = snapshot(db.parent)
    assert run(db, sql).status == "error"
    assert snapshot(db.parent) == before


@pytest.mark.parametrize(
    "sql", ["SELECT * FROM nosuch", "SELECT nosuch FROM people"], ids=["table", "column"]
)
def test_error_message_names_what_is_missing(db, sql):
    assert "nosuch" in run(db, sql).error


@pytest.mark.parametrize("max_rows", [100, 100_000])
def test_error_during_fetch(db, max_rows):
    sql = "SELECT CASE WHEN x < 900 THEN x ELSE abs(-9223372036854775807 - 1) END FROM n"
    if max_rows == 100:
        result = run(db, sql, max_rows=max_rows)
        assert result.status == "ok"
        assert result.truncated is True
    else:
        assert run(db, sql, max_rows=max_rows).status == "error"


def test_placeholder_characters_inside_strings_are_fine(db):
    assert rows(db, "SELECT '?', ':a', '@b', '$c'") == [("?", ":a", "@b", "$c")]


# Rule 7: endings


@pytest.mark.parametrize(
    "ending",
    [
        ";", " ;", ";  \n\t", " ", "\n", " -- c", " -- c\n", " /* c */", "; -- c", "; -- c\n",
        ";\n/* c */\n-- d", " /* c */ ;", " -- c\n;", "; -- a; b", "; /* a; b */",
        "; -- it's", '; /* " */',
    ],
    ids=ascii,
)
def test_harmless_endings(db, ending):
    assert rows(db, "SELECT count(*) FROM people" + ending) == [(3,)]


# Rule 8: every kind of reading

READING = {
    "select-star": ("SELECT * FROM pets WHERE id = 1", [(1, 1, "cat")]),
    "no-table": ("SELECT 1 + 1, 'a' || 'b'", [(2, "ab")]),
    "lowercase": ("select name from people where id = 2", [("bob",)]),
    "order-limit": ("SELECT name FROM people ORDER BY age DESC LIMIT 1 OFFSET 1", [("alice",)]),
    "with": ("WITH a AS (SELECT 1 AS v), b AS (SELECT v + 1 AS v FROM a) SELECT v FROM b", [(2,)]),
    "with-materialized": ("WITH a AS MATERIALIZED (SELECT 1 AS v) SELECT v FROM a", [(1,)]),
    "with-recursive": (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 4) "
        "SELECT sum(x) FROM c",
        [(10,)],
    ),
    "values": ("VALUES (1, 'a'), (2, 'b')", [(1, "a"), (2, "b")]),
    "view": ("SELECT name FROM adults ORDER BY name", [("alice",), ("carol",)]),
    "inner-join": (
        "SELECT p.name, t.kind FROM people p JOIN pets t ON t.owner = p.id ORDER BY t.id",
        [("alice", "cat"), ("alice", "dog"), ("carol", "cat")],
    ),
    "left-join": (
        "SELECT p.name, count(t.id) FROM people p LEFT JOIN pets t ON t.owner = p.id "
        "GROUP BY p.id ORDER BY p.id",
        [("alice", 2), ("bob", 0), ("carol", 1)],
    ),
    "right-join": (
        "SELECT p.name FROM people p RIGHT JOIN pets t ON t.owner = p.id WHERE t.id = 4", [(None,)],
    ),
    "full-join": ("SELECT count(*) FROM people p FULL JOIN pets t ON t.owner = p.id", [(5,)]),
    "cross-join": ("SELECT count(*) FROM people CROSS JOIN pets", [(12,)]),
    "union": ("SELECT 2 UNION SELECT 1 UNION SELECT 2 ORDER BY 1", [(1,), (2,)]),
    "union-all": ("SELECT 1 UNION ALL SELECT 1", [(1,), (1,)]),
    "intersect": ("SELECT id FROM people INTERSECT SELECT owner FROM pets", [(1,), (3,)]),
    "except": ("SELECT id FROM people EXCEPT SELECT owner FROM pets", [(2,)]),
    "window": (
        "SELECT name, rank() OVER (ORDER BY age), lag(name) OVER (ORDER BY age) "
        "FROM people ORDER BY age",
        [("bob", 1, None), ("alice", 2, "bob"), ("carol", 3, "alice")],
    ),
    "aggregates": (
        "SELECT count(*), count(score), sum(age), avg(age), min(name), max(name), total(id) "
        "FROM people",
        [(3, 2, 90, 30.0, "alice", "carol", 6.0)],
    ),
    "group-concat": ("SELECT group_concat(name, '-') FROM (SELECT name FROM people ORDER BY id)",
                     [("alice-bob-carol",)]),
    "group-by-having": (
        "SELECT kind, count(*) FROM pets GROUP BY kind HAVING count(*) > 1", [("cat", 2)],
    ),
    "distinct": ("SELECT DISTINCT kind FROM pets ORDER BY kind", [("cat",), ("dog",), ("fish",)]),
    "exists": (
        "SELECT name FROM people p WHERE NOT EXISTS (SELECT 1 FROM pets WHERE owner = p.id)",
        [("bob",)],
    ),
    "scalar-subquery": (
        "SELECT name FROM people WHERE age = (SELECT max(age) FROM people)", [("carol",)],
    ),
    "case": ("SELECT CASE WHEN age > 28 THEN 'y' ELSE 'n' END FROM people ORDER BY id",
             [("y",), ("n",), ("y",)]),
    "like": ("SELECT name FROM people WHERE name LIKE '%AR%'", [("carol",)]),
    "date-function": ("SELECT strftime('%Y', '2020-02-03')", [("2020",)]),
    "json-function": ("SELECT json_extract('{\"a\": 5}', '$.a')", [(5,)]),
    "json-table-function": ("SELECT value FROM json_each('[4, 5]')", [(4,), (5,)]),
    "big-sort": ("SELECT max(v) FROM (SELECT a.x * b.x AS v FROM n a, n b WHERE a.x <= 100 "
                 "ORDER BY v LIMIT 90000)", None),
}


@pytest.mark.parametrize("sql, expected", READING.values(), ids=READING.keys())
def test_reading(db, sql, expected):
    actual = rows(db, sql)
    if expected is None:
        assert len(actual) == 1
    else:
        assert actual == expected


# Rule 9: max_rows


@pytest.mark.parametrize("max_rows", [1, 3, 100, 999])
@pytest.mark.parametrize("extra", [-1, 0, 1], ids=["n-1", "n", "n+1"])
def test_max_rows_boundary(db, max_rows, extra):
    available = max_rows + extra
    result = run(db, f"SELECT x FROM n WHERE x <= {available} ORDER BY x", max_rows=max_rows)
    assert result.status == "ok"
    assert result.rows == [(x,) for x in range(1, min(available, max_rows) + 1)]
    assert result.truncated is (extra > 0)
    assert result.columns == ["x"]


@pytest.mark.parametrize("available, truncated", [(0, False), (1, True)])
def test_max_rows_zero(db, available, truncated):
    result = run(db, f"SELECT x FROM n WHERE x <= {available}", max_rows=0)
    assert (result.status, result.rows, result.truncated) == ("ok", [], truncated)


@pytest.mark.parametrize("extra", [0, 1], ids=["n", "n+1"])
def test_default_max_rows(db, extra):
    result = run(
        db,
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c "
        f"WHERE x < {100_000 + extra}) SELECT x FROM c",
    )
    assert result.status == "ok"
    assert len(result.rows) == 100_000
    assert result.rows[-1] == (100_000,)
    assert result.truncated is bool(extra)


def test_max_rows_stops_an_endless_result(db):
    result, wall = run_timed(db, INFINITE + "SELECT x FROM c", timeout_s=2.0, max_rows=10)
    assert result.status == "ok"
    assert result.rows == [(x,) for x in range(1, 11)]
    assert result.truncated is True
    assert wall < 2.0


# Rule 10: no rows, and column names


@pytest.mark.parametrize(
    "sql, columns",
    [
        ("SELECT * FROM hollow", ["a", "b"]),
        ("SELECT id, name AS who FROM people WHERE 0", ["id", "who"]),
        ("SELECT count(*) FROM people GROUP BY id HAVING 0", ["count(*)"]),
        ("WITH c AS (SELECT 1 AS z) SELECT z FROM c WHERE z > 1", ["z"]),
        ("SELECT name FROM people LIMIT 0", ["name"]),
    ],
    ids=["empty-table", "alias", "aggregate", "cte", "limit-zero"],
)
def test_no_rows_is_ok_with_columns(db, sql, columns):
    result = run(db, sql)
    assert result.status == "ok"
    assert result.rows == []
    assert result.columns == columns
    assert result.truncated is False


@pytest.mark.parametrize(
    "sql, columns",
    [
        ("SELECT * FROM pets", ["id", "owner", "kind"]),
        ("SELECT 1 AS x, 2 AS x", ["x", "x"]),
        ('SELECT 1 AS "a [b]", 2 AS "", 3 AS "Größe"', ["a [b]", "", "Größe"]),
        ("VALUES (1, 2)", ["column1", "column2"]),
    ],
    ids=["star", "duplicate-names", "odd-names", "values"],
)
def test_column_names(db, sql, columns):
    assert run(db, sql).columns == columns


# Rule 11: types


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("NULL", None),
        ("0", 0),
        ("1 = 1", 1),
        ("9223372036854775807", 2**63 - 1),
        ("-9223372036854775807 - 1", -(2**63)),
        ("1.0", 1.0),
        ("0.1", 0.1),
        ("9e999", math.inf),
        ("-9e999", -math.inf),
        ("''", ""),
        ("'1'", "1"),
        ("'naïve 数据 🎉'", "naïve 数据 🎉"),
        ("char(97, 0, 98)", "a\x00b"),
        ("x''", b""),
        ("x'00ff'", b"\x00\xff"),
        ("CAST('abc' AS BLOB)", b"abc"),
    ],
    ids=["null", "zero", "true", "max-int", "min-int", "whole-float", "float", "inf", "minus-inf",
         "empty-text", "digit-text", "unicode-text", "null-character-text", "empty-blob", "blob",
         "ascii-blob"],
)
def test_types(db, expression, expected):
    [(value,)] = rows(db, f"SELECT {expression}")
    assert type(value) is type(expected)
    assert value == expected


def test_types_from_a_table(db):
    assert rows(db, "SELECT * FROM people ORDER BY id") == [
        (1, "alice", 30, 1.5, b"\x00\xff"),
        (2, "bob", 25, None, None),
        (3, "carol", 35, 2.0, b""),
    ]


def test_declared_types_are_not_converted(tmp_path):
    path = build(
        tmp_path / "dates.db",
        "CREATE TABLE t(d DATE, ts TIMESTAMP, b BOOLEAN, m DECIMAL(5, 2), s VARCHAR(3));"
        "INSERT INTO t VALUES ('2020-01-02', 'not a time', 1, 2.5, 'longer');",
    )
    assert rows(path, "SELECT * FROM t") == [("2020-01-02", "not a time", 1, 2.5, "longer")]


AWKWARD_TEXT = [
    b"\xff",
    b"\xfe",
    b"\xff\xff",
    b"\xc3",
    b"\xc3\xbf",
    b"\xef\xbf\xbd",
    b"\\xff",
    b"\\\\xff",
    b"%FF",
    b"?",
    b"",
    b"caf\xe9",
    b"caf\xc3\xa9",
    b"caf",
    b"\xed\xa0\x80",
    b"\xed\xb3\xbf",
    b"\\udcff",
    b"\xf0\x9f\x8e",
    b"\xf0\x9f\x8e\x89",
    b"a\x00\xff",
    b"a\x00\xfe",
]


def test_invalid_utf8_stays_distinct(tmp_path):
    path = tmp_path / "bytes.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v TEXT)")
    conn.executemany("INSERT INTO t(v) VALUES (CAST(? AS TEXT))", [(raw,) for raw in AWKWARD_TEXT])
    conn.commit()
    conn.close()

    decoded = [value for (value,) in rows(path, "SELECT v FROM t ORDER BY id")]
    assert len(decoded) == len(AWKWARD_TEXT)
    assert all(type(value) is str for value in decoded)
    for (raw_a, a), (raw_b, b) in itertools.combinations(zip(AWKWARD_TEXT, decoded), 2):
        assert a != b, (raw_a, raw_b)

    for raw, value in zip(AWKWARD_TEXT, decoded):
        try:
            assert value == raw.decode("utf-8")
        except UnicodeDecodeError:
            pass


def test_invalid_utf8_from_an_expression(db):
    [(a, b)] = rows(db, "SELECT CAST(x'ff' AS TEXT), CAST(x'fe' AS TEXT)")
    assert type(a) is str and type(b) is str
    assert a != b


# Rule 12: double-quoted strings


@pytest.mark.parametrize(
    "sql, expected",
    [
        ('SELECT id FROM people WHERE name = "alice"', [(1,)]),
        ('SELECT "nosuch"', [("nosuch",)]),
        ('SELECT "nosuch" FROM people', [("nosuch",)] * 3),
        ('SELECT "name" FROM people WHERE id = 1', [("alice",)]),
        ('SELECT count(*) FROM pets WHERE kind IN ("cat", "dog")', [(3,)]),
        ('SELECT name FROM people WHERE name LIKE "%aro%"', [("carol",)]),
    ],
    ids=["filter", "alone", "with-table", "real-column-wins", "in-list", "like"],
)
def test_double_quoted_strings(db, sql, expected):
    assert rows(db, sql) == expected


# Rule 13: independence and threads


def test_calls_leave_no_state_behind(db):
    for sql in [
        "PRAGMA case_sensitive_like = ON",
        "CREATE TEMP TABLE people AS SELECT 1 AS id",
        "BEGIN EXCLUSIVE",
        "ATTACH ':memory:' AS other",
        "SELEC",
    ]:
        assert run(db, sql).status in REFUSED
        assert rows(db, "SELECT count(*) FROM people WHERE name LIKE 'A%'") == [(1,)]


def test_calls_see_changes_made_by_others(db):
    for expected in (4, 5, 6):
        build(db, "INSERT INTO people(name) VALUES ('new')")
        assert rows(db, "SELECT count(*) FROM people") == [(expected,)]


def test_returned_rows_belong_to_the_caller(db):
    rows(db, "SELECT id FROM people ORDER BY id").clear()
    assert rows(db, "SELECT id FROM people ORDER BY id") == [(1,), (2,), (3,)]


def test_threads_get_their_own_answers(db):
    other = build(db.parent / "other.db", "CREATE TABLE n(x); INSERT INTO n VALUES (-1);")
    before = snapshot(db.parent)

    def work(i):
        if i % 10 == 9:
            return run(other, "SELECT x FROM n").rows == [(-1,)]
        result = run(db, f"SELECT x FROM n WHERE x <= {i} ORDER BY x", max_rows=50)
        return (
            result.status == "ok"
            and result.rows == [(x,) for x in range(1, min(i, 50) + 1)]
            and result.truncated is (i > 50)
        )

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(200)))
    assert snapshot(db.parent) == before


def test_threads_mix_of_every_status(db):
    before = snapshot(db.parent)
    jobs = [
        (CROSS_JOIN, 0.3, "timeout"),
        ("SELECT count(*) FROM n", 15.0, "ok"),
        ("DELETE FROM people", 15.0, "forbidden"),
        ("SELECT nosuch FROM people", 15.0, "error"),
        ("-- c", 15.0, "empty_query"),
        ("VACUUM INTO 'fresh.db'", 15.0, "forbidden"),
    ] * 4

    def work(job):
        sql, timeout_s, _ = job
        return run(db, sql, timeout_s=timeout_s).status

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(work, jobs)) == [expected for _, _, expected in jobs]
    assert snapshot(db.parent) == before


def test_timeout_in_one_thread_does_not_stop_another(db):
    finite = "SELECT count(*) FROM n a, n b, n c WHERE a.x <= 3 AND b.x * c.x > 0"
    with ThreadPoolExecutor(2) as pool:
        survivor = pool.submit(run, db, finite, timeout_s=15.0)
        victim = pool.submit(run, db, CROSS_JOIN, timeout_s=0.2)
        assert victim.result().status == "timeout"
        assert survivor.result().rows == [(3_000_000,)]

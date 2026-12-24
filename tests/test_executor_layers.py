"""The lower safety layers must hold on their own, in case the keyword check is ever bypassed."""
import sqlite3

import pytest

from querylift.executor import _authorize, _connect, execute

WRITES = [
    "INSERT INTO t VALUES (2)", "UPDATE t SET a = 5", "DELETE FROM t", "DROP TABLE t", "CREATE TABLE u(a)",
    "CREATE TEMP TABLE u(a)", "ALTER TABLE t RENAME TO u", "WITH x AS (SELECT 1) DELETE FROM t",
    "PRAGMA user_version = 7", "ATTACH 'new.db' AS n", "VACUUM INTO 'copy.db'",
]


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "t.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE t(a); INSERT INTO t VALUES (1);")
    conn.close()
    return path


@pytest.mark.parametrize("sql", WRITES)
def test_authorizer_refuses(db, sql):
    before = db.read_bytes()
    conn = _connect(db)
    try:
        with pytest.raises(sqlite3.DatabaseError) as caught:
            conn.execute(sql).fetchall()
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
    finally:
        conn.close()
    assert db.read_bytes() == before and [p.name for p in db.parent.iterdir()] == ["t.sqlite"]


@pytest.mark.parametrize("sql", WRITES[:5] + WRITES[6:8])
def test_read_only_file_refuses_without_the_authorizer(db, sql):
    before = db.read_bytes()
    conn = _connect(db)
    conn.set_authorizer(None)
    conn.execute("PRAGMA query_only = OFF")
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(sql).fetchall()
    finally:
        conn.close()
    assert db.read_bytes() == before


def test_unknown_operations_are_denied_by_default():
    assert _authorize(9999, None, None, None, None) == sqlite3.SQLITE_DENY


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_unfinished_transaction_is_our_error(db, suffix):
    extra = db.with_name(db.name + suffix)
    extra.write_bytes(b"")
    assert execute(db, "SELECT a FROM t").rows == [(1,)]
    extra.write_bytes(b"x")
    with pytest.raises(sqlite3.DatabaseError, match="unfinished"):
        execute(db, "SELECT a FROM t")


def test_many_comments_do_not_cause_slow_matching(db):
    assert execute(db, "/* a */ " * 20_000 + "SELECT a FROM t").rows == [(1,)]
    assert execute(db, "/* a */ " * 20_000).status == "empty_query"


@pytest.mark.parametrize("value", ["zeroblob(4000000)", "hex(zeroblob(2000000))"], ids=["blob", "text"])
def test_total_result_size_is_bounded(db, value):
    counter = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 1000)"
    result = execute(db, f"{counter} SELECT {value} FROM c")
    assert result.status == "ok" and result.truncated
    assert 100_000_000 < sum(len(v) for (v,) in result.rows) <= 104_000_000


def test_slow_preparation_is_reported_as_a_timeout(db):
    steps = ", ".join(f"a{i} AS (SELECT 1 FROM a{i - 1} x JOIN a{i - 1} y)" for i in range(1, 12))
    result = execute(db, f"WITH a0 AS (SELECT * FROM t), {steps} SELECT count(*) FROM a11", timeout_s=0.01)
    assert result.status == "timeout"

import sqlite3

import pytest

from querylift.ambiguity import is_ambiguous, reordered_copies, with_tie_breakers
from querylift.executor import execute


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ambiguity")
    path = folder / "t.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE ship(name TEXT PRIMARY KEY, built INT, kind TEXT);
        INSERT INTO ship VALUES ('Ada', 1990, 'x'), ('Bob', 1990, 'x'), ('Cy', 1980, 'y'), ('Di', 1970, 'y');
        CREATE TABLE pair(a INT, b INT, r INT);
        INSERT INTO pair VALUES (1, 2, 0), (2, 1, 0);
        CREATE VIEW old AS SELECT name FROM ship WHERE built < 1985;
    """)
    conn.close()
    copies = folder / "copies"
    copies.mkdir()
    return path, reordered_copies(path, copies)


@pytest.mark.parametrize("sql, expected", [
    ("SELECT name FROM ship ORDER BY built DESC LIMIT 1", True),
    ("SELECT name FROM ship ORDER BY built ASC LIMIT 1", False),
    ("SELECT name FROM ship ORDER BY built", True),
    ("SELECT name FROM ship ORDER BY built -- newest last", True),
    ("SELECT kind FROM ship ORDER BY built", False),
    ("SELECT name FROM ship ORDER BY name LIMIT 2;", False),
    ("SELECT name FROM ship LIMIT 1", True),
    ("SELECT name FROM ship", False),
    ("SELECT name FROM old", False),
    ("SELECT count(*), kind FROM ship GROUP BY kind", False),
    ("SELECT name FROM ship GROUP BY kind", True),
    ("SELECT name, max(built) FROM ship WHERE kind = 'y' GROUP BY kind", False),
    ("SELECT kind FROM ship GROUP BY kind ORDER BY count(*) DESC LIMIT 1", True),
    ("SELECT name FROM ship WHERE kind = (SELECT kind FROM ship GROUP BY kind ORDER BY count(*) LIMIT 1)", True),
    ("SELECT name FROM ship WHERE built = (SELECT max(built) FROM ship) ORDER BY name", False),
    ("SELECT a, b FROM pair ORDER BY r", True),
    ("SELECT name FROM ship UNION SELECT kind FROM ship ORDER BY name LIMIT 1", False),
    ("SELECT nothing FROM ship", None),
])
def test_is_ambiguous(world, sql, expected):
    assert is_ambiguous(*world, sql) is expected


def test_copies_hold_the_same_rows_in_other_orders(world):
    path, copies = world
    results = [execute(c, "SELECT * FROM ship").rows for c in copies]
    assert all(sorted(r) == sorted(execute(path, "SELECT * FROM ship").rows) for r in results)
    assert len({tuple(r) for r in results}) >= 3


def test_tie_breakers_go_before_limit_and_leave_window_functions_alone():
    sql = "SELECT a, rank() OVER (ORDER BY b) FROM t WHERE x IN (SELECT y FROM u ORDER BY z LIMIT 3) ORDER BY c LIMIT 5"
    assert " ".join(with_tie_breakers(sql, 2, "ASC").split()) == (
        "SELECT a, rank() OVER (ORDER BY b) FROM t WHERE x IN (SELECT y FROM u ORDER BY z , 1 ASC LIMIT 3) "
        "ORDER BY c , 1 ASC, 2 ASC LIMIT 5"
    )

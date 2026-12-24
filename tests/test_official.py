"""Each intended difference from the official Spider check, on a pair that triggers it."""
import sqlite3
import sys

import pytest

from querylift.data import ROOT
from querylift.evaluator import score_prediction

OFFICIAL = ROOT / "third_party" / "test_suite_sql_eval"
pytestmark = pytest.mark.skipif(not OFFICIAL.exists(), reason="official evaluator not downloaded")


@pytest.fixture(scope="module")
def official():
    sys.path.insert(0, str(OFFICIAL))
    try:
        import exec_eval
    finally:
        sys.path.remove(str(OFFICIAL))
    return exec_eval


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE t(a INT, b REAL, c TEXT);
        INSERT INTO t VALUES (1, 0.1, 'x'), (2, 0.2, 'x'), (3, 0.3, 'y');
    """)
    conn.close()
    return path


# gold, prediction, ours, official with DISTINCT kept, official default
CASES = {
    "same query": ("SELECT a FROM t", "SELECT a FROM t", True, True, True),
    "wrong values": ("SELECT a FROM t", "SELECT a + 1 FROM t", False, False, False),
    "column order": ("SELECT a, c FROM t", "SELECT c, a FROM t", True, True, True),
    "DISTINCT missing": ("SELECT DISTINCT c FROM t", "SELECT c FROM t", False, False, True),
    "DISTINCT inside count": ("SELECT count(DISTINCT c) FROM t", "SELECT count(c) FROM t", False, False, True),
    "ORDER BY only in a subquery": (
        "SELECT a FROM t WHERE a IN (SELECT a FROM t ORDER BY a LIMIT 2)", "SELECT a FROM t WHERE a < 3 ORDER BY a DESC",
        True, False, False),
    "both empty, other column count": ("SELECT a FROM t WHERE a > 9", "SELECT a, c FROM t WHERE a > 9", False, True, True),
    "float noise": ("SELECT 0.3", "SELECT 0.1 + 0.2", True, False, False),
    "operator with a space": ("SELECT a FROM t WHERE a >= 2", "SELECT a FROM t WHERE a > = 2", False, True, True),
}


@pytest.mark.parametrize("gold, pred, ours, strict, default", CASES.values(), ids=CASES.keys())
def test_agreement_and_intended_differences(official, db, gold, pred, ours, strict, default):
    assert score_prediction(db, gold, pred).correct is ours
    for keep_distinct, expected in ((True, strict), (False, default)):
        assert bool(official.eval_exec_match(str(db), pred, gold, False, keep_distinct, False)) is expected

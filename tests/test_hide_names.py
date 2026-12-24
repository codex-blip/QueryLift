"""`hide_names`, and examples with their own schema."""
import sqlite3

import pytest

from querylift.data import load_split
from querylift.prompts import build_prompt, build_rag_prompt, build_turns, schema_text
from querylift.retrieval import hide_names, skeleton


@pytest.mark.parametrize("sql, hidden", [
    ("SELECT name FROM singer WHERE Name = 'x'", "SELECT column1 FROM table1 WHERE column1 = 'x'"),
    ("SELECT T1.a, count(*) FROM t AS T1 JOIN u AS T2 ON T1.id = T2.id GROUP BY T2.b",
     "SELECT T1.column1, COUNT(*) FROM table1 AS T1 JOIN table2 AS T2 ON T1.column2 = T2.column2 GROUP BY T2.column3"),
    ('SELECT a FROM t WHERE b = "New York"', 'SELECT column1 FROM table1 WHERE column2 = "New York"'),
    ("SELECT t.a FROM t", "SELECT table1.column1 FROM table1"),
    ("SELECT a, count(*) AS n FROM t GROUP BY a ORDER BY n", "SELECT column1, COUNT(*) AS n FROM table1 GROUP BY column1 ORDER BY n"),
    ("not sql ((", "not sql (("),
])
def test_examples(sql, hidden):
    assert hide_names(sql) == hidden


def test_no_train_query_changes_its_structure():
    # Every fifth: about a thousand queries.
    different = [e.gold_sql for e in load_split("train")[::5] if skeleton(hide_names(e.gold_sql)) != skeleton(e.gold_sql)]
    assert different == []


@pytest.fixture
def path(tmp_path):
    conn = sqlite3.connect(tmp_path / "x.sqlite")
    conn.execute("CREATE TABLE t (a INT)")
    conn.commit()
    conn.close()
    return tmp_path / "x.sqlite"


def test_turns_look_like_the_real_prompt(path):
    schema = schema_text("ddl_inline", path)
    turns = build_turns("ddl_inline", path, "Q?", [("One?", "SELECT\n 1", schema), ("Two?", "SELECT 2", schema)])
    assert [m["role"] for m in turns] == ["user", "assistant"] * 2 + ["user"]
    assert [m["content"] for m in turns] == [
        build_prompt("ddl_inline", path, "Two?"), "SELECT 2", build_prompt("ddl_inline", path, "One?"), "SELECT 1",
        build_prompt("ddl_inline", path, "Q?"),
    ]


def test_schema_stands_before_its_question(path):
    prompt = build_rag_prompt("ddl_inline", path, "Q?", [("One?", "SELECT 1", "SCHEMA A\n\nB"), ("Two?", "SELECT 2")])
    assert prompt == (
        "Example questions about other databases, with their SQL:\n\nQuestion: Two?\nSQL: SELECT 2\n\n"
        "SCHEMA A\n\nB\n\nQuestion: One?\nSQL: SELECT 1\n\n"
        + schema_text("ddl_inline", path) + "\n\nWrite one SQLite query that answers this question:\nQ?"
    )

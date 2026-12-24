"""Prompts with retrieved examples and a limited schema, rules 12, 13 and 15 of the prompts contract."""
import sqlite3

import pytest

from querylift.prompts import FORMATS, build_prompt, build_rag_prompt, schema_text

QUESTION = "How many {parks} are there?"
TASK = f"\n\nWrite one SQLite query that answers this question:\n{QUESTION}"
EXAMPLES = [("Best?", "SELECT a FROM t"), ("Second\n  one?", "SELECT b\nFROM\t u  WHERE c = '{x}'"), ("Third?", "SELECT 3")]

STADIUM = "CREATE TABLE Stadium (id INTEGER PRIMARY KEY, name TEXT, twin INT, FOREIGN KEY (twin) REFERENCES Stadium(id))"
CONCERT = "CREATE TABLE concert (stadium_id INT, year INT{})"
CONCERT_KEY = ", FOREIGN KEY (stadium_id) REFERENCES Stadium(id)"
TICKET = "CREATE TABLE ticket (year INT, stadium INT{}, FOREIGN KEY (stadium) REFERENCES Stadium(id))"
TICKET_KEY = ", FOREIGN KEY (year) REFERENCES concert(year)"
ROWS = {"stadium": "INSERT INTO Stadium VALUES (1, 'Old Park', NULL)", "concert": "INSERT INTO concert VALUES (1, 2020)",
        "ticket": "INSERT INTO ticket VALUES (2020, 1)"}

STADIUM_TEXT = """\
CREATE TABLE Stadium (
  id INTEGER PRIMARY KEY, -- 1
  name TEXT, -- 'Old Park'
  twin INT,
  FOREIGN KEY (twin) REFERENCES Stadium(id)
);"""
CONCERT_TEXT = """\
CREATE TABLE concert (
  stadium_id INT, -- 1
  year INT, -- 2020
  FOREIGN KEY (stadium_id) REFERENCES Stadium(id)
);"""
CONCERT_ALONE = """\
CREATE TABLE concert (
  stadium_id INT, -- 1
  year INT -- 2020
);"""
TICKET_TEXT = """\
CREATE TABLE ticket (
  year INT, -- 2020
  stadium INT, -- 1
  FOREIGN KEY (year) REFERENCES concert(year),
  FOREIGN KEY (stadium) REFERENCES Stadium(id)
);"""
SCHEMA = f"{STADIUM_TEXT}\n\n{CONCERT_TEXT}\n\n{TICKET_TEXT}"
BLOCK = """\
Example questions about other databases, with their SQL:

Question: Third?
SQL: SELECT 3

Question: Second one?
SQL: SELECT b FROM u WHERE c = '{x}'

Question: Best?
SQL: SELECT a FROM t"""


def create(path, *statements):
    conn = sqlite3.connect(path)
    conn.executescript(";\n".join(statements))
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return create(tmp_path_factory.mktemp("rag") / "db.sqlite", STADIUM, CONCERT.format(CONCERT_KEY),
                  TICKET.format(TICKET_KEY), *ROWS.values())


# Rule 12

@pytest.mark.parametrize("format", [f for f in FORMATS if f != "qwen"])
def test_nothing_to_add_gives_the_baseline_prompt(db, format):
    question = f" {QUESTION}\n"
    for options in ({}, {"place": "before"}, {"place": "after"}, {"tables": None}):
        assert build_rag_prompt(format, db, question, [], **options) == build_prompt(format, db, question), options


# Rule 13

@pytest.mark.parametrize("options, expected", [
    ({}, f"{BLOCK}\n\n{SCHEMA}{TASK}"),
    ({"place": "before"}, f"{BLOCK}\n\n{SCHEMA}{TASK}"),
    ({"place": "after"}, f"{SCHEMA}\n\n{BLOCK}{TASK}"),
    ({"place": "after", "tables": {"concert"}}, f"{CONCERT_ALONE}\n\n{BLOCK}{TASK}"),
    ({"tables": {"stadium"}}, f"{BLOCK}\n\n{STADIUM_TEXT}{TASK}"),
])
def test_whole_prompt(db, options, expected):
    examples = list(EXAMPLES)
    assert build_rag_prompt("ddl_inline", db, f"  {QUESTION} \n", examples, **options) == expected
    assert examples == EXAMPLES


@pytest.mark.parametrize("format", [f for f in FORMATS if f != "qwen"])
@pytest.mark.parametrize("place", ["before", "after"])
def test_one_example_in_every_format(db, format, place):
    block = "Example questions about other databases, with their SQL:\n\nQuestion: Best?\nSQL: SELECT a FROM t"
    parts = [block, schema_text(format, db)]
    if place == "after":
        parts.reverse()
    assert build_rag_prompt(format, db, QUESTION, EXAMPLES[:1], place) == "\n\n".join(parts) + TASK


@pytest.mark.parametrize("place", ["", "Before", "middle", None])
@pytest.mark.parametrize("examples", [EXAMPLES, []], ids=["examples", "no examples"])
def test_unknown_place(db, place, examples):
    with pytest.raises(ValueError):
        build_rag_prompt("ddl_inline", db, QUESTION, examples, place=place)


def test_unknown_format(db):
    with pytest.raises(ValueError):
        build_rag_prompt("xml", db, QUESTION, EXAMPLES)


# Rule 14

@pytest.mark.parametrize("tables, expected", [
    ({"stadium"}, STADIUM_TEXT),  # a table may refer to itself
    ({"concert"}, CONCERT_ALONE),
    ({"concert", "stadium"}, f"{STADIUM_TEXT}\n\n{CONCERT_TEXT}"),
    ({"ticket", "stadium"}, f"{STADIUM_TEXT}\n\n" + TICKET_TEXT.replace("  FOREIGN KEY (year) REFERENCES concert(year),\n", "")),
    ({"stadium", "concert", "ticket"}, SCHEMA),
])
def test_limited_tables(db, tables, expected):
    assert build_rag_prompt("ddl_inline", db, QUESTION, [], tables=tables) == expected + TASK


@pytest.mark.parametrize("format", [f for f in FORMATS if f != "qwen"])
@pytest.mark.parametrize("tables, statements", [
    ({"stadium"}, [STADIUM]), ({"concert"}, [CONCERT.format("")]),
    ({"stadium", "ticket"}, [STADIUM, TICKET.format("")]),
], ids=["stadium", "concert", "stadium and ticket"])
def test_limited_tables_look_like_a_smaller_database(db, tmp_path, format, tables, statements):
    small = create(tmp_path / "small.sqlite", *statements, *(ROWS[t] for t in sorted(tables)))
    assert build_rag_prompt(format, db, QUESTION, [], tables=tables) == build_prompt(format, small, QUESTION)


def test_no_foreign_key_line_when_every_key_is_left_out(db):
    text = "Table concert, columns = [stadium_id, year]"
    assert build_rag_prompt("names_fk", db, QUESTION, [], tables={"concert"}) == text + TASK


@pytest.mark.parametrize("examples", [[], [("How many?", "SELECT 1")]])
def test_qwen_takes_no_examples(db, examples):
    with pytest.raises(ValueError):
        build_rag_prompt("qwen", db, QUESTION, examples)

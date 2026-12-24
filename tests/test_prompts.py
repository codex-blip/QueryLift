import dataclasses
import inspect
import itertools
import shutil
import sqlite3
from functools import cache, partial

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from querylift.prompts import FORMATS, RULES, build_prompt, schema_text
from querylift.schema import Column, ForeignKey, Table, example_rows, example_values, read_schema

DDL_FORMATS = ("ddl", "ddl_rows", "ddl_values", "ddl_inline")

STADIUM_SQL = "CREATE TABLE stadium (id INTEGER PRIMARY KEY, name TEXT)"
CONCERT_SQL = """CREATE TABLE concert (stadium_id INT, year INT, "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year), FOREIGN KEY (stadium_id) REFERENCES stadium(id))"""
CONTRACT_SCRIPT = f"""
{STADIUM_SQL};
{CONCERT_SQL};
INSERT INTO stadium VALUES (1, 'Old Park'), (2, NULL);
INSERT INTO concert VALUES (1, 2020, 'O''Hare');
"""

CONTRACT_TEXTS = {
    "names": """\
Table stadium, columns = [id, name]
Table concert, columns = [stadium_id, year, "Home Town"]""",
    "names_fk": """\
Table stadium, columns = [id, name]
Table concert, columns = [stadium_id, year, "Home Town"]
Foreign_keys = [concert.stadium_id = stadium.id]""",
    "ddl": """\
CREATE TABLE stadium (
  id INTEGER PRIMARY KEY,
  name TEXT
);

CREATE TABLE concert (
  stadium_id INT,
  year INT,
  "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year),
  FOREIGN KEY (stadium_id) REFERENCES stadium(id)
);""",
    "ddl_rows": """\
CREATE TABLE stadium (
  id INTEGER PRIMARY KEY,
  name TEXT
);
/*
Example rows:
id | name
1 | 'Old Park'
2 | NULL
*/

CREATE TABLE concert (
  stadium_id INT,
  year INT,
  "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year),
  FOREIGN KEY (stadium_id) REFERENCES stadium(id)
);
/*
Example rows:
stadium_id | year | "Home Town"
1 | 2020 | 'O''Hare'
*/""",
    "ddl_values": """\
CREATE TABLE stadium (
  id INTEGER PRIMARY KEY,
  name TEXT
);
/*
Example values:
id: 1, 2
name: 'Old Park'
*/

CREATE TABLE concert (
  stadium_id INT,
  year INT,
  "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year),
  FOREIGN KEY (stadium_id) REFERENCES stadium(id)
);
/*
Example values:
stadium_id: 1
year: 2020
"Home Town": 'O''Hare'
*/""",
    "ddl_inline": """\
CREATE TABLE stadium (
  id INTEGER PRIMARY KEY, -- 1, 2
  name TEXT -- 'Old Park'
);

CREATE TABLE concert (
  stadium_id INT, -- 1
  year INT, -- 2020
  "Home Town" VARCHAR(20), -- 'O''Hare'
  PRIMARY KEY (stadium_id, year),
  FOREIGN KEY (stadium_id) REFERENCES stadium(id)
);""",
    "qwen": """\
CREATE TABLE stadium (id INTEGER PRIMARY KEY, name TEXT);
/*
3 example rows:
SELECT * FROM stadium LIMIT 3;
id    name
1    Old Park
2    None
*/

CREATE TABLE concert (stadium_id INT, year INT, "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year), FOREIGN KEY (stadium_id) REFERENCES stadium(id));
/*
3 example rows:
SELECT * FROM concert LIMIT 3;
stadium_id    year    Home Town
1    2020    O'Hare
*/

""",
}

TASK = "\n\nWrite one SQLite query that answers this question:\n"

KEYWORDS = """
ABORT ACTION ADD AFTER ALL ALTER ALWAYS ANALYZE AND AS ASC ATTACH AUTOINCREMENT BEFORE BEGIN BETWEEN BY CASCADE CASE
CAST CHECK COLLATE COLUMN COMMIT CONFLICT CONSTRAINT CREATE CROSS CURRENT CURRENT_DATE CURRENT_TIME CURRENT_TIMESTAMP
DATABASE DEFAULT DEFERRABLE DEFERRED DELETE DESC DETACH DISTINCT DO DROP EACH ELSE END ESCAPE EXCEPT EXCLUDE EXCLUSIVE
EXISTS EXPLAIN FAIL FILTER FIRST FOLLOWING FOR FOREIGN FROM FULL GENERATED GLOB GROUP GROUPS HAVING IF IGNORE IMMEDIATE
IN INDEX INDEXED INITIALLY INNER INSERT INSTEAD INTERSECT INTO IS ISNULL JOIN KEY LAST LEFT LIKE LIMIT MATCH
MATERIALIZED NATURAL NO NOT NOTHING NOTNULL NULL NULLS OF OFFSET ON OR ORDER OTHERS OUTER OVER PARTITION PLAN PRAGMA
PRECEDING PRIMARY QUERY RAISE RANGE RECURSIVE REFERENCES REGEXP REINDEX RELEASE RENAME REPLACE RESTRICT RETURNING RIGHT
ROLLBACK ROW ROWS SAVEPOINT SELECT SET TABLE TEMP TEMPORARY THEN TIES TO TRANSACTION TRIGGER UNBOUNDED UNION UNIQUE
UPDATE USING VACUUM VALUES VIEW VIRTUAL WHEN WHERE WINDOW WITH WITHIN WITHOUT
""".split()


def quoted(name):
    return '"' + name.replace('"', '""') + '"'


@cache
def usable_as_a_table(name):
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(f"CREATE TABLE {name} (x INT)")
        return conn.execute("SELECT name FROM sqlite_master").fetchall() == [(name,)]
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def usable_without_quotes(name):
    if not usable_as_a_table(name):
        return False
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(f"CREATE TABLE t ({name} INT)")
        conn.execute("INSERT INTO t VALUES (7)")
        return (conn.execute("SELECT * FROM t").description[0][0] == name
                and conn.execute(f"SELECT {name} FROM t").fetchall() == [(7,)])
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def written(name):
    return name if usable_without_quotes(name) else quoted(name)


def build(path, script, rows=()):
    """Runs the script, then inserts `rows` into the table t."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")
    conn.executescript(script)
    if rows:
        conn.executemany(f"INSERT INTO t VALUES ({', '.join('?' * len(rows[0]))})", rows)
    conn.commit()
    conn.close()
    return path


def structure(conn):
    """Columns, types, primary and foreign keys of every table, as SQLite's own PRAGMAs report them."""
    found = []
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY rowid").fetchall():
        columns = [(name, type_, key) for _, name, type_, _, _, key in conn.execute(f"PRAGMA table_info({quoted(table)})")]
        links = sorted(conn.execute(f"PRAGMA foreign_key_list({quoted(table)})"), key=lambda r: (-r[0], r[1]))
        found.append((table, columns, [link[1:5] for link in links]))
    conn.close()
    return found


def structure_of_file(path):
    return structure(sqlite3.connect(path))


def structure_of_sql(script):
    conn = sqlite3.connect(":memory:")
    conn.executescript(script)
    return structure(conn)


def snapshot(directory):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}


@pytest.fixture
def make_db(tmp_path):
    return lambda script, rows=(): build(tmp_path / "db.sqlite", script, rows)


@pytest.fixture(scope="module")
def contract_db(tmp_path_factory):
    return build(tmp_path_factory.mktemp("contract") / "db.sqlite", CONTRACT_SCRIPT)


@pytest.fixture(scope="module")
def new_path(tmp_path_factory):
    directory, numbers = tmp_path_factory.mktemp("many"), itertools.count()
    return lambda: directory / f"{next(numbers)}.sqlite"


# The shape of the interface


def test_formats():
    assert FORMATS == ("names", "names_fk", "ddl", "ddl_rows", "ddl_values", "ddl_inline", "qwen")


@pytest.mark.parametrize("cls, fields", [
    (Column, ["name", "type"]),
    (ForeignKey, ["columns", "table", "ref_columns"]),
    (Table, ["name", "columns", "primary_key", "foreign_keys", "sql"]),
], ids=["Column", "ForeignKey", "Table"])
def test_records_are_frozen(cls, fields):
    assert [f.name for f in dataclasses.fields(cls)] == fields
    record = cls(*fields)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(record, fields[0], "other")


@pytest.mark.parametrize("function", [example_rows, example_values])
def test_three_examples_by_default(function):
    parameters = inspect.signature(function).parameters
    assert list(parameters) == ["db_path", "table", "n"]
    assert parameters["n"].default == 3


# The database of the contract


def test_contract_schema(contract_db):
    stadium = Table("stadium", (Column("id", "INTEGER"), Column("name", "TEXT")), ("id",), (), STADIUM_SQL)
    concert = Table(
        "concert", (Column("stadium_id", "INT"), Column("year", "INT"), Column("Home Town", "VARCHAR(20)")),
        ("stadium_id", "year"), (ForeignKey(("stadium_id",), "stadium", ("id",)),), CONCERT_SQL,
    )
    assert read_schema(contract_db) == (stadium, concert)
    assert example_rows(contract_db, stadium) == [(1, "Old Park"), (2, None)]
    assert example_rows(contract_db, concert) == [(1, 2020, "O'Hare")]
    assert example_values(contract_db, stadium) == {"id": [1, 2], "name": ["Old Park"]}
    assert example_values(contract_db, concert) == {"stadium_id": [1], "year": [2020], "Home Town": ["O'Hare"]}


@pytest.mark.parametrize("format", CONTRACT_TEXTS)
def test_contract_text(contract_db, format):
    text = schema_text(format, contract_db)
    if format == "qwen":  # the contract leaves open whether this header follows the quoting rule
        text = text.replace('year    "Home Town"', "year    Home Town")
    assert text == CONTRACT_TEXTS[format]


@pytest.mark.parametrize("format", DDL_FORMATS)
def test_contract_ddl_recreates_the_schema(contract_db, format):
    assert structure_of_sql(schema_text(format, contract_db)) == structure_of_file(contract_db)


def test_whole_prompt(contract_db):
    assert build_prompt("names", contract_db, "How many stadiums are there?") == """\
Table stadium, columns = [id, name]
Table concert, columns = [stadium_id, year, "Home Town"]

Write one SQLite query that answers this question:
How many stadiums are there?"""


def test_whole_qwen_prompt(make_db):
    path = make_db(f"{STADIUM_SQL}; INSERT INTO stadium VALUES (1, 'Old Park'), (2, NULL);")
    assert build_prompt("qwen", path, "How many stadiums are there?") == """\
CREATE TABLE stadium (id INTEGER PRIMARY KEY, name TEXT);
/*
3 example rows:
SELECT * FROM stadium LIMIT 3;
id    name
1    Old Park
2    None
*/

-- Using valid SQLite, answer the following questions for the tables provided above.
Question: How many stadiums are there?

Please output only the final SQL query, starts with keyword `SELECT`."""


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("question", [
    "What do {question}, {0}, {schema_text} and {} mean?", "Is %s 100% of %(question)s?", "Say \"it's\" \\n \\1 `x`",
    "First line\n\n  second   line", "Où est le stade 東京? 😀",
], ids=["braces", "percent signs", "quotes and backslashes", "inner whitespace", "not ASCII"])
def test_question_is_copied_literally(contract_db, format, question):
    prompt = build_prompt(format, contract_db, question)
    if format == "qwen":
        assert prompt == (
            schema_text(format, contract_db)
            + "-- Using valid SQLite, answer the following questions for the tables provided above.\nQuestion: "
            + question + "\n\nPlease output only the final SQL query, starts with keyword `SELECT`.")
    else:
        assert prompt == schema_text(format, contract_db) + TASK + question


@pytest.mark.parametrize("format", [f for f in FORMATS if f != "qwen"])
def test_question_is_stripped(contract_db, format):
    expected = schema_text(format, contract_db) + TASK + "How  many?"
    assert build_prompt(format, contract_db, " \n\tHow  many? \r\n") == expected


def test_qwen_accepts_no_rules_but_none(contract_db):
    assert build_prompt("qwen", contract_db, "Who?", rules="none") == build_prompt("qwen", contract_db, "Who?")
    for name in RULES.keys() - {"none"}:
        with pytest.raises(ValueError):
            build_prompt("qwen", contract_db, "Who?", name)


@pytest.mark.parametrize("format", ["", "DDL", "ddl ", "ddl_", "row", "names, ddl"],
                         ids=["empty", "upper case", "trailing space", "prefix", "part", "two formats"])
def test_unknown_format(contract_db, format):
    with pytest.raises(ValueError):
        schema_text(format, contract_db)
    with pytest.raises(ValueError):
        build_prompt(format, contract_db, "How many?")


@pytest.mark.parametrize("format", FORMATS)
def test_text_depends_only_on_format_and_content(contract_db, tmp_path, format):
    copy = tmp_path / "another name.db"
    shutil.copyfile(contract_db, copy)
    first = schema_text(format, contract_db)
    assert first == schema_text(format, contract_db) == schema_text(format, copy) == schema_text(format, str(copy))
    assert build_prompt(format, contract_db, "Who?") == build_prompt(format, copy, "Who?")


# Reading tables, columns and primary keys


def test_tables_come_in_creation_order(make_db):
    path = make_db("""
        CREATE TABLE zebra (x); CREATE TABLE apple (x); CREATE TABLE Mango (x); CREATE TABLE kiwi (x);
        DROP TABLE zebra; CREATE INDEX a_index ON kiwi (x); CREATE TABLE zebra (x);
    """)
    assert [t.name for t in read_schema(path)] == ["apple", "Mango", "kiwi", "zebra"]
    assert schema_text("names", path) == "\n".join(
        f"Table {name}, columns = [x]" for name in ["apple", "Mango", "kiwi", "zebra"])


def test_views_and_internal_tables_are_left_out(make_db):
    path = make_db("""
        CREATE TABLE counted (id INTEGER PRIMARY KEY AUTOINCREMENT, x TEXT);
        CREATE INDEX by_x ON counted (x);
        CREATE VIEW glimpse AS SELECT x FROM counted;
        CREATE TRIGGER loud AFTER DELETE ON counted BEGIN DELETE FROM counted; END;
        CREATE TABLE sqlite3_notes (x);
        CREATE TABLE SQLITEX (x);
        INSERT INTO counted (x) VALUES ('a');
        ANALYZE;
    """)
    names = [name for name, *_ in structure_of_file(path)]
    assert {"sqlite_sequence", "sqlite_stat1"} < set(names)
    assert [t.name for t in read_schema(path)] == ["counted", "sqlite3_notes", "SQLITEX"]
    for format in FORMATS:
        text = schema_text(format, path)
        assert not any(name in text for name in ["sqlite_sequence", "sqlite_stat1", "glimpse"])
        assert "sqlite3_notes" in text


def test_database_without_tables(make_db):
    path = make_db("CREATE VIEW v AS SELECT 1 AS x")
    assert read_schema(path) == ()
    assert [schema_text(format, path) for format in FORMATS] == [""] * len(FORMATS)


@pytest.mark.parametrize("declared, type_, line", [
    ("", "", "x"),
    ("varchar(20)", "varchar(20)", "x varchar(20)"),
    ("decimal(10, 2)", "decimal(10, 2)", "x decimal(10, 2)"),
    ("UNSIGNED BIG INT", "UNSIGNED BIG INT", "x UNSIGNED BIG INT"),
    ("Integer(11)", "Integer(11)", "x Integer(11)"),
    ("geometry", "geometry", "x geometry"),
    ("INTEGER PRIMARY KEY AUTOINCREMENT", "INTEGER", "x INTEGER PRIMARY KEY"),
    ("PRIMARY KEY", "", "x PRIMARY KEY"),
    ("NOT NULL DEFAULT 5", "", "x"),
    ("VARCHAR(20) NOT NULL DEFAULT 'a, b' UNIQUE CHECK (x <> 'INT')", "VARCHAR(20)", "x VARCHAR(20)"),
    ("TEXT COLLATE NOCASE", "TEXT", "x TEXT"),
], ids=["no type", "length", "two numbers", "several words", "mixed case", "made up", "autoincrement", "no type but key",
        "no type but constraint", "constraints", "collation"])
def test_column_types(make_db, declared, type_, line):
    path = make_db(f"CREATE TABLE t (x {declared})")
    (table,) = read_schema(path)
    assert table.columns == (Column("x", type_),)
    assert schema_text("ddl", path) == f"CREATE TABLE t (\n  {line}\n);"


@pytest.mark.parametrize("body, key, ddl", [
    ("(a INT, b TEXT)", (), "a INT,\n  b TEXT"),
    ("(a INT PRIMARY KEY, b TEXT)", ("a",), "a INT PRIMARY KEY,\n  b TEXT"),
    ("(a INT, b TEXT PRIMARY KEY)", ("b",), "a INT,\n  b TEXT PRIMARY KEY"),
    ("(a INT, Bee TEXT, PRIMARY KEY (BEE))", ("Bee",), "a INT,\n  Bee TEXT PRIMARY KEY"),
    ("(a INT, b TEXT, PRIMARY KEY (a, b))", ("a", "b"), "a INT,\n  b TEXT,\n  PRIMARY KEY (a, b)"),
    ("(a INT, b, c TEXT, PRIMARY KEY (C, a))", ("c", "a"), "a INT,\n  b,\n  c TEXT,\n  PRIMARY KEY (c, a)"),
    ("(a INT, b TEXT, PRIMARY KEY (b, a)) WITHOUT ROWID", ("b", "a"), "a INT,\n  b TEXT,\n  PRIMARY KEY (b, a)"),
    ("(a INT UNIQUE, b TEXT NOT NULL UNIQUE)", (), "a INT,\n  b TEXT"),
], ids=["none", "on the column", "last column", "single, on its own line", "composite", "not in column order",
        "without rowid", "unique is not a key"])
def test_primary_keys(make_db, body, key, ddl):
    path = make_db(f"CREATE TABLE t {body}")
    assert read_schema(path)[0].primary_key == key
    assert schema_text("ddl", path) == f"CREATE TABLE t (\n  {ddl}\n);"


def test_sql_is_the_stored_text(make_db):
    script = """create  table if not exists  Odd (a INT, -- first; column
        b TEXT DEFAULT 'x;y' /* second */ , UNIQUE (a, b)) ;"""
    path = make_db(script)
    conn = sqlite3.connect(path)
    ((stored,),) = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table'").fetchall()
    conn.close()
    assert "-- first; column\n" in stored
    assert read_schema(path)[0].sql == stored
    assert schema_text("qwen", path) == (
        f"{stored};\n/*\n3 example rows:\nSELECT * FROM Odd LIMIT 3;\na    b\n*/\n\n")


# Foreign keys

PARENTS = """
CREATE TABLE Stadium (Id INTEGER PRIMARY KEY, Name TEXT);
CREATE TABLE seat (row_no INT, block TEXT, PRIMARY KEY (block, row_no));
CREATE TABLE log (entry TEXT);
"""
TO_STADIUM = ForeignKey(("a",), "Stadium", ("Id",))


@pytest.mark.parametrize("body, expected", [
    ("a INT REFERENCES Stadium(Id)", [TO_STADIUM]),
    ("a INT, FOREIGN KEY (a) REFERENCES STADIUM(iD)", [TO_STADIUM]),
    ("a INT, FOREIGN KEY (A) REFERENCES Stadium(Id)", [TO_STADIUM]),
    ("a INT REFERENCES stadium", [TO_STADIUM]),
    ("a TEXT REFERENCES stadium(NAME)", [ForeignKey(("a",), "Stadium", ("Name",))]),
    ("a TEXT, b INT, FOREIGN KEY (a, b) REFERENCES SEAT", [ForeignKey(("a", "b"), "seat", ("block", "row_no"))]),
    ("a INT, b TEXT, FOREIGN KEY (b, a) REFERENCES seat(Block, ROW_NO)",
     [ForeignKey(("b", "a"), "seat", ("block", "row_no"))]),
    ("a INT, b TEXT, FOREIGN KEY (a, b) REFERENCES seat(row_no, block)",
     [ForeignKey(("a", "b"), "seat", ("row_no", "block"))]),
    ("a INTEGER PRIMARY KEY, b INT REFERENCES CHILD(A)", [ForeignKey(("b",), "child", ("a",))]),
    ("a INT REFERENCES later(x)", [ForeignKey(("a",), "Later", ("X",))]),
    ("a INT REFERENCES nowhere(id)", []),
    ("a INT REFERENCES nowhere", []),
    ("a INT REFERENCES stadium(nope)", []),
    ("a INT, b TEXT, FOREIGN KEY (a, b) REFERENCES seat(row_no, nope)", []),
    ("a TEXT REFERENCES log", []),
], ids=["on the column", "target in other case", "own column in other case", "no target column", "target is not a key",
        "no target columns, composite", "composite", "composite, not in key order", "to itself", "to a later table",
        "missing table", "missing table, no target column", "missing column", "one of two columns missing",
        "no target column, no primary key"])
def test_foreign_keys(make_db, body, expected):
    path = make_db(f"{PARENTS} CREATE TABLE child ({body}); CREATE TABLE Later (X INT);")
    tables = {t.name: t for t in read_schema(path)}
    assert tables["child"].foreign_keys == tuple(expected)
    pairs = [f"child.{a} = {k.table}.{b}" for k in expected for a, b in zip(k.columns, k.ref_columns)]
    line = f"\nForeign_keys = [{', '.join(pairs)}]" if pairs else ""
    assert schema_text("names_fk", path) == schema_text("names", path) + line


MANY_KEYS = PARENTS + """
CREATE TABLE visit (
  s2 INT REFERENCES stadium(id), row_no INT, block TEXT, s1 INT REFERENCES stadium, bad INT REFERENCES nowhere(id),
  FOREIGN KEY (row_no, block) REFERENCES seat(row_no, block),
  FOREIGN KEY (bad) REFERENCES stadium(nope),
  FOREIGN KEY (s1) REFERENCES visit(s2),
  FOREIGN KEY (block) REFERENCES log(entry)
);
CREATE TABLE note (visit_id INT REFERENCES visit(s1));
"""


def test_foreign_keys_keep_their_order_when_some_are_left_out(make_db):
    path = make_db(MANY_KEYS)
    *_, visit, note = read_schema(path)
    assert visit.foreign_keys == (
        ForeignKey(("s2",), "Stadium", ("Id",)),
        ForeignKey(("s1",), "Stadium", ("Id",)),
        ForeignKey(("row_no", "block"), "seat", ("row_no", "block")),
        ForeignKey(("s1",), "visit", ("s2",)),
        ForeignKey(("block",), "log", ("entry",)),
    )
    assert schema_text("names_fk", path).splitlines()[-1] == (
        "Foreign_keys = [visit.s2 = Stadium.Id, visit.s1 = Stadium.Id, visit.row_no = seat.row_no, "
        "visit.block = seat.block, visit.s1 = visit.s2, visit.block = log.entry, note.visit_id = visit.s1]")
    assert schema_text("ddl", path).split("\n\n", 3)[3] == """\
CREATE TABLE visit (
  s2 INT,
  row_no INT,
  block TEXT,
  s1 INT,
  bad INT,
  FOREIGN KEY (s2) REFERENCES Stadium(Id),
  FOREIGN KEY (s1) REFERENCES Stadium(Id),
  FOREIGN KEY (row_no, block) REFERENCES seat(row_no, block),
  FOREIGN KEY (s1) REFERENCES visit(s2),
  FOREIGN KEY (block) REFERENCES log(entry)
);

CREATE TABLE note (
  visit_id INT,
  FOREIGN KEY (visit_id) REFERENCES visit(s1)
);"""


def test_ddl_ends_cleanly_when_every_foreign_key_is_left_out(make_db):
    path = make_db("CREATE TABLE t (a INT REFERENCES nowhere(id), b INT, FOREIGN KEY (b) REFERENCES t(nope))")
    assert schema_text("ddl", path) == "CREATE TABLE t (\n  a INT,\n  b INT\n);"
    assert schema_text("names_fk", path) == "Table t, columns = [a, b]"


# Example rows and values


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9])
def test_first_n_rows(make_db, n):
    rows = [("e", 5), ("b", None), (None, 4), ("b", 1), ("a", 2)]
    path = make_db("CREATE TABLE t (a TEXT, b INT)", rows)
    assert example_rows(path, read_schema(path)[0], n) == rows[:n]


@pytest.mark.parametrize("n, expected", [
    (1, {"b": ["d"], "a": [2]}), (2, {"b": ["d", "a"], "a": [2, 1]}), (3, {"b": ["d", "a", "c"], "a": [2, 1]}),
    (9, {"b": ["d", "a", "c", "b"], "a": [2, 1]}),
], ids=[1, 2, 3, 9])
def test_first_n_distinct_values(make_db, n, expected):
    rows = [(None, None, 2), ("d", None, 2), ("d", None, 1), ("a", None, 2), (None, None, 1), ("c", None, 1), ("b", None, 1)]
    path = make_db("CREATE TABLE t (b TEXT, empty TEXT, a INT)", rows)
    values = example_values(path, read_schema(path)[0], n)
    assert values == expected
    assert list(values) == ["b", "a"]


@pytest.mark.parametrize("script", [
    "CREATE TABLE t (a TEXT PRIMARY KEY, b TEXT, c INT); CREATE INDEX i ON t (b)",
    "CREATE TABLE t (a TEXT, b TEXT, c INT); CREATE UNIQUE INDEX i ON t (a, b, c); CREATE INDEX j ON t (b DESC, c, a)",
    """CREATE TABLE t (a TEXT, b TEXT, c INT); CREATE INDEX i ON t (a, b, c); ANALYZE;
       INSERT INTO sqlite_stat1 VALUES ('t', 'i', '4 1 1 1 sz=2')""",
], ids=["key and index", "covering indexes", "index that looks cheaper than the table"])
def test_first_means_table_order_not_index_order(make_db, script):
    rows = [("d", "z", 1), ("b", "y", 2), ("c", "z", 3), ("a", "x", 4)]
    path = make_db(script, rows)
    (table,) = read_schema(path)
    assert example_rows(path, table) == rows[:3]
    assert example_values(path, table) == {"a": ["d", "b", "c"], "b": ["z", "y", "x"], "c": [1, 2, 3]}


def test_equal_looking_values_of_different_types_are_distinct(make_db):
    path = make_db("CREATE TABLE t (v)", [("1",), (1,), (b"1",), (1,), ("",), (0,)])
    values = example_values(path, read_schema(path)[0], 9)["v"]
    assert [(type(v), v) for v in values] == [(str, "1"), (int, 1), (bytes, b"1"), (str, ""), (int, 0)]


def test_rows_keep_every_storage_class(make_db):
    rows = [(None, 1, 1.0, "1", b"1"), (2**63 - 1, -2**63, 1e300, "", b""), (float("inf"), 0, 0.1, "\n é😀", b"\x00\xff")]
    path = make_db("CREATE TABLE t (a, b, c, d, e)", rows)
    result = example_rows(path, read_schema(path)[0])
    assert result == rows
    assert [[type(v) for v in row] for row in result] == [[type(v) for v in row] for row in rows]


@pytest.mark.parametrize("ddl, rows", [
    ("CREATE TABLE t (rowid TEXT, v INT)", [("c", 1), ("b", 2), ("a", 3)]),
    ("CREATE TABLE t (rowid TEXT, oid TEXT, _rowid_ TEXT)", [("c", "a", "b"), ("b", "c", "a"), ("a", "b", "c")]),
    ("CREATE TABLE t (k TEXT PRIMARY KEY, v INT) WITHOUT ROWID", [("a", 3), ("b", 1), ("c", 2)]),
], ids=["column called rowid", "every alias of rowid taken", "without rowid"])
def test_tables_whose_rowid_cannot_be_used(make_db, ddl, rows):
    path = make_db(ddl, rows)
    (table,) = read_schema(path)
    assert example_rows(path, table) == rows
    names = [c.name for c in table.columns]
    assert example_values(path, table) == {name: [row[i] for row in rows] for i, name in enumerate(names)}


def test_empty_table(make_db):
    path = make_db("CREATE TABLE t (a INT, b)")
    (table,) = read_schema(path)
    assert example_rows(path, table) == []
    assert example_values(path, table) == {}
    ddl = "CREATE TABLE t (\n  a INT,\n  b\n);"
    assert [schema_text(format, path) for format in DDL_FORMATS] == [ddl] * 4
    assert schema_text("qwen", path) == (
        "CREATE TABLE t (a INT, b);\n/*\n3 example rows:\nSELECT * FROM t LIMIT 3;\na    b\n*/\n\n")


def test_columns_with_only_nulls(make_db):
    path = make_db("CREATE TABLE t (a INT, b TEXT, c TEXT, d TEXT)", [(1, None, "x", None), (1, None, None, None)])
    assert example_values(path, read_schema(path)[0]) == {"a": [1], "c": ["x"]}
    assert schema_text("ddl_inline", path) == """\
CREATE TABLE t (
  a INT, -- 1
  b TEXT,
  c TEXT, -- 'x'
  d TEXT
);"""
    assert schema_text("ddl_values", path).endswith("\n);\n/*\nExample values:\na: 1\nc: 'x'\n*/")
    assert schema_text("ddl_rows", path).endswith(
        "\n);\n/*\nExample rows:\na | b | c | d\n1 | NULL | 'x' | NULL\n1 | NULL | NULL | NULL\n*/")


def test_table_with_nothing_but_nulls(make_db):
    path = make_db("CREATE TABLE t (a INT, b TEXT)", [(None, None)])
    assert example_values(path, read_schema(path)[0]) == {}
    ddl = "CREATE TABLE t (\n  a INT,\n  b TEXT\n);"
    assert schema_text("ddl_values", path) == schema_text("ddl_inline", path) == schema_text("ddl", path) == ddl
    assert schema_text("ddl_rows", path) == ddl + "\n/*\nExample rows:\na | b\nNULL | NULL\n*/"


def test_texts_show_at_most_three_examples(make_db):
    path = make_db("CREATE TABLE t (a INT, b TEXT)", [(4, "p"), (4, "q"), (3, "r"), (2, "s"), (1, "t")])
    assert schema_text("ddl_rows", path).endswith("\nExample rows:\na | b\n4 | 'p'\n4 | 'q'\n3 | 'r'\n*/")
    assert schema_text("ddl_values", path).endswith("\nExample values:\na: 4, 3, 2\nb: 'p', 'q', 'r'\n*/")
    assert schema_text("ddl_inline", path).endswith("(\n  a INT, -- 4, 3, 2\n  b TEXT -- 'p', 'q', 'r'\n);")
    assert schema_text("qwen", path).endswith("\na    b\n4    p\n4    q\n3    r\n*/\n\n")


VALUES = {
    "zero": (0, "0"),
    "largest int": (2**63 - 1, "9223372036854775807"),
    "smallest int": (-2**63, "-9223372036854775808"),
    "whole float": (2.0, "2.0"),
    "inexact float": (0.1 + 0.2, "0.30000000000000004"),
    "large float": (1e300, "1e+300"),
    "small float": (-1.5e-7, "-1.5e-07"),
    "infinity": (float("inf"), "inf"),
    "empty text": ("", "''"),
    "digits as text": ("1", "'1'"),
    "text NULL": ("NULL", "'NULL'"),
    "quote": ("O'Hare", "'O''Hare'"),
    "only quotes": ("''", "''''''"),
    "double quotes": ('say "hi"', "'say \"hi\"'"),
    "backslash": ("a\\nb", "'a\\nb'"),
    "newline": ("a\nb", "'a b'"),
    "run of whitespace": ("a \t\r\n\f\v  b\n\nc", "'a b c'"),
    "outer whitespace": ("  a\n", "' a '"),
    "only whitespace": (" \n ", "' '"),
    "40 characters": ("x" * 40, "'" + "x" * 40 + "'"),
    "41 characters": ("x" * 41, "'" + "x" * 40 + "...'"),
    "40 characters, not ASCII": ("é😀" * 20, "'" + "é😀" * 20 + "'"),
    "41 characters, not ASCII": ("é😀" * 20 + "é", "'" + "é😀" * 20 + "...'"),
    "40 quotes": ("'" * 40, "'" + "''" * 40 + "'"),
    "cut right after a quote": ("x" * 39 + "'yz", "'" + "x" * 39 + "''...'"),
    "cut right before a quote": ("x" * 40 + "'", "'" + "x" * 40 + "...'"),
    "cut right after a space": ("x" * 39 + "\n\nyz", "'" + "x" * 39 + " ...'"),
    "40 characters once whitespace is joined": ("x" * 20 + " " * 9 + "y" * 19, "'" + "x" * 20 + " " + "y" * 19 + "'"),
    "blob": (b"\x00\xff", "<blob>"),
    "blob that looks like text": (b"text", "<blob>"),
    "empty blob": (b"", "<blob>"),
    "line comment": ("a -- b", "'a -- b'"),
    "comment start": ("a /* b", "'a /* b'"),
    "statement": ("'); DROP TABLE t; --", "'''); DROP TABLE t; --'"),
}


@pytest.mark.parametrize("value, shown", VALUES.values(), ids=VALUES)
def test_how_values_are_written(make_db, value, shown):
    path = make_db("CREATE TABLE t (v, w INT)", [(value, 1)])
    ddl = "CREATE TABLE t (\n  v,\n  w INT\n);"
    expected = {
        "ddl_inline": f"CREATE TABLE t (\n  v, -- {shown}\n  w INT -- 1\n);",
        "ddl_values": f"{ddl}\n/*\nExample values:\nv: {shown}\nw: 1\n*/",
        "ddl_rows": f"{ddl}\n/*\nExample rows:\nv | w\n{shown} | 1\n*/",
    }
    assert {format: schema_text(format, path) for format in expected} == expected
    original = structure_of_file(path)
    for text in expected.values():
        assert structure_of_sql(text) == original


def test_end_of_a_block_comment_does_not_matter_inline(make_db):
    path = make_db("CREATE TABLE t (v, w INT)", [("a */ b", 1)])
    text = schema_text("ddl_inline", path)
    assert text == "CREATE TABLE t (\n  v, -- 'a */ b'\n  w INT -- 1\n);"
    assert structure_of_sql(text) == structure_of_file(path)


@pytest.mark.parametrize("value, shown", [
    (None, "None"), (2.0, "2.0"), (2**63 - 1, "9223372036854775807"), ("O'Hare", "O'Hare"), ("", ""),
    ("a \n\t b", "a \n\t b"), ("x" * 100, "x" * 100), (b"\x00'", "b\"\\x00'\""),
], ids=["null", "float", "int", "quote", "empty text", "whitespace", "long text", "blob"])
def test_how_qwen_writes_values(make_db, value, shown):
    path = make_db("CREATE TABLE t (v, w INT)", [(value, 1)])
    assert schema_text("qwen", path) == (
        f"CREATE TABLE t (v, w INT);\n/*\n3 example rows:\nSELECT * FROM t LIMIT 3;\nv    w\n{shown}    1\n*/\n\n")


# Names

ODD_NAMES = {
    "space": "Home Town", "space at the end": "id ", "only a space": " ", "double quote": 'say "hi"',
    "only a double quote": '"', "single quote": "it's", "backtick": "a`b", "brackets": "[a]", "closing bracket": "a]b",
    "percent": "100% sure", "only percent": "%", "percent s": "%s", "braces": "{0}{name}", "keyword": "order",
    "capital keyword": "SELECT", "mixed-case keyword": "Group", "digit first": "2020_total", "only digits": "2020",
    "hyphen": "first-name", "dot": "main.t", "parentheses": "ratings_(millions)", "comma": "a, b", "semicolon": "a;b",
    "line comment": "a--b", "comment start": "a/*b", "comment end": "a*/b", "question mark": "ok?", "colon first": ":id",
    "at sign first": "@id", "dollar first": "$id", "backslash": "a\\b", "newline": "a\nb", "tab": "a\tb",
    "byte order mark first": "\ufeffid",
}


@pytest.mark.parametrize("name", ODD_NAMES.values(), ids=ODD_NAMES)
def test_names_that_need_quotes_work_everywhere(make_db, name):
    q = quoted(name)
    path = make_db(f"""
        CREATE TABLE {q} ({q} INTEGER PRIMARY KEY, other TEXT, FOREIGN KEY (other) REFERENCES {q}({q}));
        INSERT INTO {q} VALUES (1, 'x'), (2, NULL);
    """)
    (table,) = read_schema(path)
    assert table.name == name
    assert table.columns == (Column(name, "INTEGER"), Column("other", "TEXT"))
    assert table.primary_key == (name,)
    assert table.foreign_keys == (ForeignKey(("other",), name, (name,)),)
    assert example_rows(path, table) == [(1, "x"), (2, None)]
    assert example_values(path, table) == {name: [1, 2], "other": ["x"]}

    assert schema_text("names_fk", path) == f"Table {q}, columns = [{q}, other]\nForeign_keys = [{q}.other = {q}.{q}]"
    ddl = f"CREATE TABLE {q} (\n  {q} INTEGER PRIMARY KEY,\n  other TEXT,\n  FOREIGN KEY (other) REFERENCES {q}({q})\n);"
    expected = {
        "ddl": ddl,
        "ddl_inline": ddl.replace("KEY,\n", "KEY, -- 1, 2\n", 1).replace("TEXT,\n", "TEXT, -- 'x'\n", 1),
        "ddl_rows": f"{ddl}\n/*\nExample rows:\n{q} | other\n1 | 'x'\n2 | NULL\n*/",
        "ddl_values": f"{ddl}\n/*\nExample values:\n{q}: 1, 2\nother: 'x'\n*/",
    }
    assert {format: schema_text(format, path) for format in expected} == expected
    assert schema_text("qwen", path).startswith(table.sql + ";\n/*\n3 example rows:\n")
    original = structure_of_file(path)
    for format, text in expected.items():
        if "*/" not in name or format in ("ddl", "ddl_inline"):
            assert structure_of_sql(text) == original


def test_empty_column_name(make_db):
    path = make_db('CREATE TABLE t ("" INT, b INT)', [(1, 2)])
    (table,) = read_schema(path)
    assert table.columns == (Column("", "INT"), Column("b", "INT"))
    assert example_values(path, table) == {"": [1], "b": [2]}
    assert schema_text("ddl_inline", path) == 'CREATE TABLE t (\n  "" INT, -- 1\n  b INT -- 2\n);'


@pytest.mark.parametrize("name", [
    "id", "_", "_1", "Share_in_percent", "a$b", "key", "Date", "NAME", "year", "text", "integer", "first", "last", "desc",
    "row", "by", "for", "plan", "replace", "query", "view", "match", "left", "like", "over", "window", "rowid", "true",
    "ordering", "selected", "group_id", "été", "名前", "price€", "a\xa0b",
])
def test_names_that_need_no_quotes(make_db, name):
    assert usable_without_quotes(name)
    path = make_db(f"CREATE TABLE {quoted(name)} ({quoted(name)} INT, z INT, PRIMARY KEY (z, {quoted(name)}))")
    assert schema_text("names", path) == f"Table {name}, columns = [{name}, z]"
    ddl = schema_text("ddl", path)
    assert ddl == f"CREATE TABLE {name} (\n  {name} INT,\n  z INT,\n  PRIMARY KEY (z, {name})\n);"
    assert structure_of_sql(ddl) == structure_of_file(path)


@pytest.mark.parametrize("change", [str.upper, str.lower, str.title], ids=["upper", "lower", "title"])
def test_every_keyword_is_quoted_exactly_when_sqlite_needs_it(make_db, change):
    words = [change(word) for word in KEYWORDS]
    path = make_db(f"CREATE TABLE t ({', '.join(map(quoted, words))})")
    listed = schema_text("names", path).removeprefix("Table t, columns = [").removesuffix("]").split(", ")
    assert [name.strip('"') for name in listed] == words
    assert {w for w, name in zip(words, listed) if name == quoted(w)} == {w for w in words if not usable_without_quotes(w)}


@pytest.mark.parametrize("name", ["cast", "raise", "current_date", "current_time", "current_timestamp"])
def test_keywords_that_sqlite_accepts_only_where_a_column_is_defined(make_db, name):
    path = make_db(f'CREATE TABLE t ("{name}" TEXT, z INT, PRIMARY KEY (z, "{name}"))', [("stored", 1)])
    assert example_values(path, read_schema(path)[0]) == {name: ["stored"], "z": [1]}
    assert schema_text("names", path) == f'Table t, columns = ["{name}", z]'
    assert structure_of_sql(schema_text("ddl", path)) == structure_of_file(path)


# Files


def call_everything(path):
    for table in read_schema(path):
        example_rows(path, table)
        example_values(path, table)
    for format in FORMATS:
        build_prompt(format, path, "How many?")


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_nothing_on_disk_changes(tmp_path, monkeypatch, journal_mode):
    path = build(tmp_path / "db.sqlite", f"PRAGMA journal_mode = {journal_mode}; {CONTRACT_SCRIPT}")
    monkeypatch.chdir(tmp_path)
    before = snapshot(tmp_path)
    assert list(before) == ["db.sqlite"]
    call_everything(path)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("function", [
    read_schema, partial(example_rows, table=Table("t", (Column("a", ""),), (), (), "CREATE TABLE t (a)")),
    partial(example_values, table=Table("t", (Column("a", ""),), (), (), "CREATE TABLE t (a)")),
    *(partial(schema_text, format) for format in FORMATS), partial(build_prompt, "ddl", question="How many?"),
], ids=["read_schema", "example_rows", "example_values", *FORMATS, "build_prompt"])
def test_missing_file(tmp_path, monkeypatch, function):
    monkeypatch.chdir(tmp_path)
    for path in (tmp_path / "missing.sqlite", str(tmp_path / "missing.sqlite"), "missing.sqlite", tmp_path / "no" / "such.db"):
        with pytest.raises(FileNotFoundError):
            function(db_path=path)
    assert list(tmp_path.iterdir()) == []


def test_unusual_paths(tmp_path, monkeypatch, contract_db):
    directory = tmp_path / "it's #1, 100% é"
    directory.mkdir()
    path = directory / "my db%20.sqlite"
    shutil.copyfile(contract_db, path)
    monkeypatch.chdir(directory)
    expected = read_schema(contract_db)
    for given_path in (path, str(path), path.name, f"../{directory.name}/{path.name}"):
        assert read_schema(given_path) == expected
        assert example_rows(given_path, expected[0]) == [(1, "Old Park"), (2, None)]
        assert example_values(given_path, expected[0]) == {"id": [1, 2], "name": ["Old Park"]}
        assert schema_text("ddl_values", given_path) == CONTRACT_TEXTS["ddl_values"]
    assert [p.name for p in directory.iterdir()] == [path.name]


# Text that is not valid UTF-8


def test_invalid_utf8_is_replaced(make_db):
    path = make_db("""
        CREATE TABLE t (a TEXT);
        INSERT INTO t VALUES (CAST(x'636166e9' AS TEXT)), (CAST(x'ff27206f6b' AS TEXT)), (CAST(x'eda080' AS TEXT));
    """)
    (table,) = read_schema(path)
    rows = example_rows(path, table)
    assert rows[:2] == [("caf\ufffd",), ("\ufffd' ok",)]
    assert set(rows[2][0]) == {"\ufffd"}
    assert example_values(path, table) == {"a": [value for value, in rows]}
    assert schema_text("ddl_rows", path).splitlines()[-4:-2] == ["'caf\ufffd'", "'\ufffd'' ok'"]
    for format in FORMATS:
        build_prompt(format, path, "How many?").encode("utf-8")


def test_invalid_utf8_in_the_stored_sql_is_replaced(make_db):
    path = make_db("""
        CREATE TABLE t (a TEXT /* cafX */, b);
        PRAGMA writable_schema = ON;
        UPDATE sqlite_master SET sql = CAST(replace(CAST(sql AS BLOB), 'cafX', x'636166e9') AS TEXT);
    """)
    (table,) = read_schema(path)
    assert table.sql == "CREATE TABLE t (a TEXT /* caf\ufffd */, b)"
    assert schema_text("qwen", path).startswith(table.sql + ";\n/*\n")


# Random databases

names = st.sampled_from(["x", "Name", "order", "Group", "index", "key", "by", "values", "a b", "it's", "100%", "2020"])
names |= st.text("aB1_ \"'`[](){}%;:.,-/\\\n?@#é", min_size=1, max_size=6)


@st.composite
def schemas(draw):
    def some(items, size):
        return tuple(draw(st.permutations(items))[:size])

    layout = {
        name: draw(st.lists(names, min_size=1, max_size=4, unique_by=str.lower))
        for name in draw(st.lists(names, min_size=1, max_size=3, unique_by=str.lower))
    }
    tables = []
    for name, columns in layout.items():
        types = [draw(st.sampled_from(["", "INT", "TEXT", "varchar(20)", "DOUBLE PRECISION"])) for _ in columns]
        key = some(columns, draw(st.integers(0, len(columns))))
        links = []
        for target in draw(st.lists(st.sampled_from(list(layout)), max_size=2)):
            size = draw(st.integers(1, min(len(columns), len(layout[target]))))
            links.append(ForeignKey(some(columns, size), target, some(layout[target], size)))
        parts = [f"{quoted(c)} {t}" for c, t in zip(columns, types)]
        if key:
            parts.append(f"PRIMARY KEY ({', '.join(map(quoted, key))})")
        parts += [
            f"FOREIGN KEY ({', '.join(map(quoted, link.columns))}) REFERENCES {quoted(link.table)}"
            f" ({', '.join(map(quoted, link.ref_columns))})" for link in links
        ]
        sql = f"CREATE TABLE {quoted(name)} ({', '.join(parts)})"
        tables.append(Table(name, tuple(map(Column, columns, types)), key, tuple(links), sql))
    return tuple(tables)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(tables=schemas())
def test_any_schema_is_read_and_recreated(new_path, tables):
    path = build(new_path(), ";\n".join(t.sql for t in tables))
    assert read_schema(path) == tables
    assert schema_text("names", path) == "\n".join(
        f"Table {written(t.name)}, columns = [{', '.join(written(c.name) for c in t.columns)}]" for t in tables)
    assert structure_of_sql(schema_text("ddl", path)) == structure_of_file(path)


texts = st.text("ab'\"-/*;,()\\\n\r\t ", max_size=60)


@pytest.mark.parametrize("formats, texts", [
    (["ddl_inline"], texts), (["ddl_rows", "ddl_values"], texts.filter(lambda text: "*/" not in text)),
], ids=["line comments", "block comments"])
@settings(max_examples=30, deadline=None, derandomize=True)
@given(data=st.data())
def test_any_text_value_leaves_the_ddl_intact(new_path, formats, texts, data):
    rows = data.draw(st.lists(st.tuples(texts, texts), min_size=1, max_size=4))
    path = build(new_path(), "CREATE TABLE t (a TEXT, b TEXT, FOREIGN KEY (b) REFERENCES t(a))", rows)
    for format in formats:
        assert structure_of_sql(schema_text(format, path)) == structure_of_file(path)


# Extra instructions

QUESTION = "\n\nWrite one SQLite query that answers this question:\nHow many?"


@pytest.mark.parametrize("format", [f for f in FORMATS if f != "qwen"])
@pytest.mark.parametrize("rules", RULES)
def test_rules_stand_between_schema_and_question(contract_db, format, rules):
    text = f"\n\n{RULES[rules]}" if rules != "none" else ""
    assert build_prompt(format, contract_db, " How many? ", rules) == schema_text(format, contract_db) + text + QUESTION


def test_no_rules_is_the_default_and_every_text_is_different(contract_db):
    assert RULES["none"] == "" and len(set(RULES.values())) == len(RULES)
    assert build_prompt("ddl", contract_db, "How many?") == build_prompt("ddl", contract_db, "How many?", "none")


# Gaps found while the tests were written


def test_a_name_that_works_as_a_column_but_not_as_a_table_is_quoted(make_db):
    path = make_db('CREATE TABLE "if" (a INT, "if" INT)')
    assert schema_text("names", path) == 'Table "if", columns = [a, "if"]'
    assert schema_text("ddl", path).startswith('CREATE TABLE "if" (')


def test_generated_columns_are_left_out_of_the_schema_and_of_the_rows(make_db):
    path = make_db("CREATE TABLE t (a INT, b INT, c INT AS (a + b)); INSERT INTO t (a, b) VALUES (1, 2)")
    table, = read_schema(path)
    assert [c.name for c in table.columns] == ["a", "b"]
    assert example_rows(path, table) == [(1, 2)]

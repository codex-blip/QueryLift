"""The prompt formats compared in step 2. Exact texts are in tests/SPEC.md.

Most formats change one thing in an earlier one, so that a difference in accuracy has one possible cause. Two
change several: `ddl` (the form, types and keys; analysis/step2/bare_ddl.py takes them apart) and `qwen`.
Sources: `names` and `names_fk` follow Chang & Fosler-Lussier (2023, "Columns=[]", "+ForeignKey"), `ddl`
is their CreateTable, `ddl_rows` SelectRow and `ddl_values` SelectCol. `ddl_inline` is ours. `qwen` copies
the evaluation code of the model's authors (QwenLM/Qwen3-Coder, qwencoder-eval/instruct/bird-spider), except
that it leaves out SQLite's internal table `sqlite_sequence`, which no database of val has.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .schema import Table, example_rows, example_values, read_schema

FORMATS = ("names", "names_fk", "ddl", "ddl_rows", "ddl_values", "ddl_inline", "qwen")
MAX_TEXT = 40
# Extra instructions. Each line answers a frequent kind of failure on train questions, never on val.
_NO_ALIAS = "Write every table name in full. Do not use table aliases such as T1."
_CAREFUL = """- Use only tables and columns that exist above, and join only the tables you need.
- Return exactly the columns the question asks for, and nothing else.
- Write text values exactly as they appear in the database, including upper and lower case."""
RULES = {
    "none": "",
    "no_alias": _NO_ALIAS,
    "full_names": "Put the full table name before every column, for example book.title.",
    "careful": f"Rules:\n{_CAREFUL}",
    "all": f"Rules:\n- {_NO_ALIAS}\n{_CAREFUL}",
    # A control: as long as "careful", but it says nothing about SQL.
    "neutral": """Background:
- The records were collected over several years by the staff of one office.
- They are updated about once a week, usually on a quiet morning.
- The people who ask the questions know the office well, but have never seen how the records are stored.""",
}


@lru_cache(maxsize=None)
def _needs_quotes(name: str) -> bool:
    """Ask SQLite itself: does the bare name work as a table and as a column, and does it then read that column?"""
    probe = sqlite3.connect(":memory:")
    try:
        probe.execute(f"CREATE TABLE {name} ({name} INT)")
        probe.execute(f"INSERT INTO {name} VALUES (7)")
        created = probe.execute("SELECT m.name, c.name FROM sqlite_master m, pragma_table_info(m.name) c").fetchall()
        return created != [(name, name)] or probe.execute(f"SELECT {name} FROM {name}").fetchall() != [(7,)]
    except sqlite3.Error:
        return True
    finally:
        probe.close()


def _name(name: str) -> str:
    return '"' + name.replace('"', '""') + '"' if _needs_quotes(name) else name


def _value(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return "<blob>"
    if not isinstance(value, str):
        return repr(value)
    text = re.sub(r"\s+", " ", value)
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + "..."
    return "'" + text.replace("'", "''") + "'"


def _names(tables: tuple[Table, ...], with_keys: bool) -> str:
    lines = [f"Table {_name(t.name)}, columns = [{', '.join(_name(c.name) for c in t.columns)}]" for t in tables]
    keys = [
        f"{_name(t.name)}.{_name(a)} = {_name(k.table)}.{_name(b)}"
        for t in tables for k in t.foreign_keys for a, b in zip(k.columns, k.ref_columns)
    ]
    if with_keys and keys:
        lines.append(f"Foreign_keys = [{', '.join(keys)}]")
    return "\n".join(lines)


def _create_table(table: Table, comments: dict[str, list]) -> str:
    lines = []  # (definition, values to show as a comment)
    for c in table.columns:
        key = "PRIMARY KEY" if table.primary_key == (c.name,) else ""
        lines.append((" ".join(part for part in (_name(c.name), c.type, key) if part), comments.get(c.name)))
    if len(table.primary_key) > 1:
        lines.append((f"PRIMARY KEY ({', '.join(map(_name, table.primary_key))})", None))
    for k in table.foreign_keys:
        source, target = (", ".join(map(_name, names)) for names in (k.columns, k.ref_columns))
        lines.append((f"FOREIGN KEY ({source}) REFERENCES {_name(k.table)}({target})", None))
    body = []
    for i, (definition, values) in enumerate(lines):
        comma = "," if i < len(lines) - 1 else ""
        comment = f" -- {', '.join(map(_value, values))}" if values else ""
        body.append(f"  {definition}{comma}{comment}")
    return f"CREATE TABLE {_name(table.name)} (\n" + "\n".join(body) + "\n);"


def _ddl(db_path: str, tables: tuple[Table, ...], format: str) -> str:
    blocks = []
    for table in tables:
        values = example_values(db_path, table) if format in ("ddl_values", "ddl_inline") else {}
        block = _create_table(table, values if format == "ddl_inline" else {})
        if format == "ddl_rows" and (rows := example_rows(db_path, table)):
            lines = [" | ".join(_name(c.name) for c in table.columns)]
            lines += [" | ".join(map(_value, row)) for row in rows]
            block += "\n/*\nExample rows:\n" + "\n".join(lines) + "\n*/"
        if format == "ddl_values" and values:
            lines = [f"{_name(column)}: {', '.join(map(_value, vs))}" for column, vs in values.items()]
            block += "\n/*\nExample values:\n" + "\n".join(lines) + "\n*/"
        blocks.append(block)
    return "\n\n".join(blocks)


def _qwen(db_path: str, tables: tuple[Table, ...]) -> str:
    out = ""
    for table in tables:
        out += f"{table.sql};\n/*\n3 example rows:\nSELECT * FROM {table.name} LIMIT 3;\n"
        rows = [[c.name for c in table.columns]] + [[str(v) for v in row] for row in example_rows(db_path, table)]
        out += "".join("    ".join(row) + "\n" for row in rows) + "*/\n\n"
    return out


def _only(tables: tuple[Table, ...], shown: frozenset[str]) -> tuple[Table, ...]:
    """Leave out all other tables, and foreign keys that point to them."""
    return tuple(
        replace(t, foreign_keys=tuple(k for k in t.foreign_keys if k.table.lower() in shown))
        for t in tables if t.name.lower() in shown
    )


@lru_cache(maxsize=None)
def _schema_text(format: str, db_path: str, shown: frozenset[str] | None = None) -> str:
    tables = read_schema(db_path)
    if shown is not None:
        tables = _only(tables, shown)
    if format in ("names", "names_fk"):
        return _names(tables, with_keys=format == "names_fk")
    if format == "qwen":
        return _qwen(db_path, tables)
    return _ddl(db_path, tables, format)


def schema_text(format: str, db_path: str | Path, tables: set[str] | None = None) -> str:
    """`tables` (lower-case names) limits the text to these tables."""
    if format not in FORMATS:
        raise ValueError(f"unknown format {format!r}; choose from {FORMATS}")
    return _schema_text(format, str(db_path), None if tables is None else frozenset(tables))


def build_prompt(format: str, db_path: str | Path, question: str, rules: str = "none") -> str:
    schema = schema_text(format, db_path)
    if format == "qwen":
        if rules != "none":
            raise ValueError("the qwen format is a copy of the authors' prompt; it takes no rules")
        return (
            f"{schema}-- Using valid SQLite, answer the following questions for the tables provided above.\n"
            f"Question: {question}\n\nPlease output only the final SQL query, starts with keyword `SELECT`."
        )
    rules_text = f"{RULES[rules]}\n\n" if RULES[rules] else ""
    return f"{schema}\n\n{rules_text}Write one SQLite query that answers this question:\n{question.strip()}"


def build_rag_prompt(
    format: str, db_path: str | Path, question: str, examples: list[tuple[str, ...]], place: str = "before",
    tables: set[str] | None = None,
) -> str:
    """The step 2 prompt plus solved examples of other databases, best first: (question, SQL) or (question, SQL, schema)."""
    if place not in ("before", "after"):
        raise ValueError(f"unknown place {place!r}")
    if format == "qwen":
        raise ValueError("the qwen format is a copy of the authors' prompt; it takes no examples")
    schema = schema_text(format, db_path, tables)
    task = f"Write one SQLite query that answers this question:\n{question.strip()}"
    # Reversed: the best example stands last, closest to the question.
    shown = [
        "".join(f"{s}\n\n" for s in own_schema) + f"Question: {' '.join(q.split())}\nSQL: {' '.join(sql.split())}"
        for q, sql, *own_schema in reversed(examples)
    ]
    block = ["\n\n".join(["Example questions about other databases, with their SQL:", *shown])] if examples else []
    return "\n\n".join([*block, schema, task] if place == "before" else [schema, *block, task])


def build_turns(
    format: str, db_path: str | Path, question: str, examples: list[tuple[str, str, str]],
) -> list[dict[str, str]]:
    """The examples (question, SQL, schema text; best first) as finished turns of a chat, then the step 2 prompt."""
    messages = []
    for q, sql, own_schema in reversed(examples):
        task = f"{own_schema}\n\nWrite one SQLite query that answers this question:\n{q.strip()}"
        messages += [{"role": "user", "content": task}, {"role": "assistant", "content": " ".join(sql.split())}]
    return [*messages, {"role": "user", "content": build_prompt(format, db_path, question)}]

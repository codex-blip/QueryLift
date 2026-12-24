"""Read a database's schema and a few example values from the SQLite file itself.

Nothing comes from Spider's own schema file, so this works for any SQLite database.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Column:
    name: str
    type: str


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[ForeignKey, ...]
    sql: str


def _open(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
    conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    return conn


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_schema(db_path: str | Path) -> tuple[Table, ...]:
    with closing(_open(db_path)) as conn:
        found = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite!_%' ESCAPE '!' ORDER BY rowid"
        ).fetchall()
        columns, keys, links = {}, {}, {}
        for name, _ in found:
            info = conn.execute("SELECT name, type, pk FROM pragma_table_info(?) ORDER BY cid", (name,)).fetchall()
            columns[name] = tuple(Column(c, t) for c, t, _ in info)
            keys[name] = tuple(c for c, _, pk in sorted(info, key=lambda row: row[2]) if pk)
            # SQLite numbers foreign keys from the last declared to the first.
            links[name] = conn.execute(
                'SELECT id, "table", "from", "to" FROM pragma_foreign_key_list(?) ORDER BY id DESC, seq', (name,)
            ).fetchall()

    spelling = {name.lower(): name for name in columns}

    def foreign_keys(name: str) -> tuple[ForeignKey, ...]:
        grouped: dict[int, list] = {}
        for key_id, table, source, target in links[name]:
            grouped.setdefault(key_id, []).append((table, source, target))
        result = []
        for parts in grouped.values():
            table = spelling.get(parts[0][0].lower())
            if table is None:
                continue
            by_name = {c.name.lower(): c.name for c in columns[table]}
            targets = [t for _, _, t in parts]
            if targets[0] is None:  # REFERENCES other_table, without naming columns
                targets = list(keys[table])
            targets = [by_name.get(t.lower()) for t in targets]
            if len(targets) == len(parts) and None not in targets:
                result.append(ForeignKey(tuple(s for _, s, _ in parts), table, tuple(targets)))
        return tuple(result)

    return tuple(Table(name, columns[name], keys[name], foreign_keys(name), sql) for name, sql in found)


def example_rows(db_path: str | Path, table: Table, n: int = 3) -> list[tuple]:
    columns = ", ".join(_quote(c.name) for c in table.columns)
    with closing(_open(db_path)) as conn:
        return conn.execute(f"SELECT {columns} FROM {_quote(table.name)} NOT INDEXED LIMIT ?", (n,)).fetchall()


def example_values(db_path: str | Path, table: Table, n: int = 3) -> dict[str, list]:
    """The first n distinct values of every column that has any, in the order of the table's rows."""
    out = {}
    with closing(_open(db_path)) as conn:
        for column in table.columns:
            name = _quote(column.name)
            rows = conn.execute(
                f"SELECT DISTINCT {name} FROM {_quote(table.name)} NOT INDEXED WHERE {name} IS NOT NULL LIMIT ?", (n,)
            ).fetchall()
            if rows:
                out[column.name] = [value for (value,) in rows]
    return out

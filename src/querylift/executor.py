"""Run untrusted SQL against a SQLite file: read-only, with a time limit and a row cap.

Independent layers stop writes: statements that start with a non-reading keyword are refused, an
authorizer allows only the operations that reading needs, `query_only` is set, and the file is opened
read-only. The contract is in tests/SPEC.md.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_ROWS = 100_000

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_MAX_VALUE_BYTES = 10_000_000  # stops one expression from building a gigantic string
_MAX_RESULT_BYTES = 100_000_000  # text and blobs of all rows together; max_rows does not bound memory
_OPS_BETWEEN_CHECKS = 1_000  # SQLite VM steps between two looks at the clock

# Blanks, semicolons and comments before the first word. Possessive, so it cannot backtrack.
_LEADING = re.compile(r"(?:\s|;|--[^\n]*+|/\*(?>.*?(?:\*/|\Z)))*+", re.DOTALL)
_NOT_READING = frozenset(
    "alter analyze attach begin commit create delete detach drop end explain insert pragma reindex "
    "release replace rollback savepoint update vacuum".split()
)


@dataclass(frozen=True)
class ExecResult:
    status: str  # "ok" | "error" | "forbidden" | "timeout" | "empty_query"
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0


def _authorize(action, arg1, arg2, _db, _trigger):
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _decode(raw: bytes) -> str:
    # Lossless for invalid UTF-8, so different bytes never become equal text.
    return raw.decode("utf-8", errors="surrogateescape")


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    for suffix in ("-wal", "-journal"):  # immutable=1 would silently ignore these unfinished writes
        extra = path.with_name(path.name + suffix)
        if extra.exists() and extra.stat().st_size:
            raise sqlite3.DatabaseError(f"unfinished transaction: {extra}")
    # immutable=1 also stops SQLite from creating lock or journal files next to the database.
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True, isolation_level=None)
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()  # raises if not a database
    except BaseException:
        conn.close()
        raise
    conn.text_factory = _decode
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_VALUE_BYTES)
    conn.set_authorizer(_authorize)
    return conn


def execute(
    db_path: str | Path,
    sql: str | None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ExecResult:
    if not isinstance(sql, str | None):
        raise TypeError(f"sql must be str or None, not {type(sql).__name__}")
    conn = _connect(db_path)
    start = time.perf_counter()
    deadline = start + timeout_s

    def fail(status: str, message: str) -> ExecResult:
        return ExecResult(status, error=message, elapsed_ms=(time.perf_counter() - start) * 1000)

    try:
        body = sql[_LEADING.match(sql).end():] if sql else ""
        if not body:
            return fail("empty_query", "no SQL")
        first_word = re.match(r"\w*", body).group().lower()
        if first_word in _NOT_READING:
            return fail("forbidden", f"{first_word.upper()} is not allowed")
        conn.set_progress_handler(lambda: time.perf_counter() > deadline, _OPS_BETWEEN_CHECKS)
        cursor = conn.execute(sql)
        if cursor.description is None:
            return fail("forbidden", "the statement returns no result")
        columns = [d[0] for d in cursor.description]
        rows, size, truncated = [], 0, False
        for row in cursor:
            if len(rows) == max_rows or size > _MAX_RESULT_BYTES:
                truncated = True
                break
            rows.append(row)
            size += sum(len(v) for v in row if isinstance(v, (str, bytes)))
        elapsed_ms = (time.perf_counter() - start) * 1000
        if elapsed_ms > timeout_s * 1000:  # one long function call cannot be interrupted
            return fail("timeout", f"exceeded {timeout_s} s")
        return ExecResult("ok", rows, columns, truncated, None, elapsed_ms)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError, MemoryError) as e:
        code = getattr(e, "sqlite_errorcode", None)
        if code == sqlite3.SQLITE_INTERRUPT or time.perf_counter() > deadline:
            return fail("timeout", f"exceeded {timeout_s} s")
        message = str(e) or type(e).__name__
        denied = code == sqlite3.SQLITE_AUTH or message.startswith("not authorized")
        return fail("forbidden" if denied else "error", message)
    finally:
        conn.close()

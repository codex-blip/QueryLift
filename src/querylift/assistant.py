"""Everything together, for one question at a time: find the database and its tables, answer, check, ask again or vote.

Used by the web app. `Assistant.ask` yields one event after another, so that the page can show every step while it happens.
The parts are the ones measured in steps 2 to 5: same prompts, same model, same rules.
"""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator

from .answers import extract_sql
from .correct import Results, decided, first_that_finds, is_empty, repair, run_once, vote
from .data import ROOT, SPLITS, db_path, load_split
from .evaluator import compare_results
from .executor import ExecResult
from .prompts import build_rag_prompt, schema_text
from .retrieval import BM25, fuse, load_pool, mask_question, ranking, table_text, used_tables
from .schema import example_values, read_schema

FORMAT = "ddl_inline"
SHOWN_ROWS = 200
SHOWN_CHARACTERS = 1000  # of one value
SEARCH_BATCH = 8  # texts at once for the search model, which shares the 6 GB with the main model
# The voters of step 4, in the same order: (what the page calls it, best tables or None for all, examples, seed or 0 for greedy)
VOTERS = [
    ("all tables", None, None, 0), ("best 5 tables", 5, None, 0), ("best 3 tables", 3, None, 0),
    ("3 random examples", None, "random", 0), ("3 similar examples", None, "similar", 0),
    *((f"random answer {seed}", None, None, seed) for seed in (1, 2, 3, 4)),
]
TEMPERATURE = 0.5


def as_table(result: ExecResult) -> dict:
    """A result that fits into JSON."""
    def cell(value):
        if isinstance(value, bytes):
            return f"<{len(value)} bytes>"
        if isinstance(value, str):
            text = value.encode("utf-8", "replace").decode("utf-8")
            return text if len(text) <= SHOWN_CHARACTERS else f"{text[:SHOWN_CHARACTERS]} … ({len(text):,} characters)"
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)  # JSON has no infinity
        return str(value) if isinstance(value, int) and abs(value) > 2**53 else value  # JavaScript would round it

    return {"status": result.status, "error": result.error, "columns": result.columns, "n_rows": len(result.rows),
            "truncated": result.truncated, "rows": [[cell(v) for v in row] for row in result.rows[:SHOWN_ROWS]]}


def same_result(a: ExecResult, b: ExecResult) -> bool:
    return a.status == b.status == "ok" and compare_results(a.rows, b.rows, len(a.columns), len(b.columns), False).equal


class Assistant:
    def __init__(self, generator, embedder, databases: list[str]):
        """`generator` answers prompts, `embedder` turns texts into vectors (None: search by keywords only)."""
        self.generator, self.embedder, self.databases = generator, embedder, sorted(databases)
        self.gpu = threading.Lock()  # one GPU: questions asked at the same time take turns, one answer of the model each
        self.schemas = {db: read_schema(db_path(db)) for db in self.databases}
        self.tables = [(db, t) for db in self.databases for t in self.schemas[db]]
        texts = [table_text(db, t, example_values(db_path(db), t)) for db, t in self.tables]
        self.table_words, self.table_vectors = BM25(texts), self._vectors(texts) if embedder else None
        self.pool = load_pool()
        schemas = {db: read_schema(db_path(db)) for db in {e.db_id for e in self.pool.examples}}
        stored = [mask_question(e.question, schemas[e.db_id]) for e in self.pool.examples]
        self.example_words, self.example_vectors = BM25(stored), self._vectors(stored) if embedder else None

    def _vectors(self, texts: list[str]):
        with self.gpu:
            return self.embedder.encode(texts, SEARCH_BATCH)

    def rank_tables(self, question: str) -> list[tuple[str, str]]:
        """All tables of all databases, the best first, by the search `hybrid_values` of step 3."""
        orders = [ranking(self.table_words.scores(question))]
        if self.embedder:
            from .embed import QUERY_START
            orders.append(ranking(self.table_vectors @ self._vectors([QUERY_START + question])[0]))
        return [(self.tables[i][0], self.tables[i][1].name) for i in fuse(orders)]

    def similar_examples(self, question: str, db_id: str, n: int = 3) -> list:
        masked = mask_question(question, self.schemas[db_id])
        scores = self.example_vectors @ self._vectors([masked])[0] if self.embedder else self.example_words.scores(masked)
        return [self.pool.examples[i] for i in self.pool.pick(ranking(scores), db_id, n)]

    def random_examples(self, question: str, db_id: str, n: int = 3) -> list:
        return [self.pool.examples[i] for i in self.pool.pick(self.pool.random_order(db_id, question), db_id, n)]

    def _write(self, prompt, seed: int = 0) -> str | None:
        with self.gpu:  # never held during a `yield`: a page that is closed in the middle would block all later questions
            self.generator.temperature, self.generator.seed = (TEMPERATURE, seed) if seed else (0.0, 0)
            return extract_sql(self.generator.answer_start + self.generator.generate([prompt])[0].text)

    def ask(self, question: str, db_id: str | None = None, careful: bool = True) -> Iterator[dict]:
        """`careful`: a vote over up to 9 answers. Otherwise the first answer that finds something, which is usually the first."""
        question = " ".join(question.split())
        if not question:
            raise ValueError("empty question")
        if db_id is not None and db_id not in self.schemas:
            raise ValueError(f"unknown database {db_id!r}")
        start = time.perf_counter()
        ranked = self.rank_tables(question)
        found = list(dict.fromkeys(db for db, _ in ranked))[:5]
        given, db_id = db_id is not None, db_id or found[0]
        path = db_path(db_id)
        order = [t for db, t in ranked if db == db_id]
        yield {"type": "context", "database": db_id, "given": given, "found": found, "tables": [
            {"name": t.name, "rank": order.index(t.name) + 1, "columns": [{"name": c.name, "type": c.type} for c in t.columns],
             "keys": [f"{', '.join(k.columns)} → {k.table}.{', '.join(k.ref_columns)}" for k in t.foreign_keys]}
            for t in sorted(self.schemas[db_id], key=lambda t: order.index(t.name))],
            "schema": schema_text(FORMAT, path), "seconds": time.perf_counter() - start}

        examples = {None: []}
        results: Results = {}  # no query runs twice for one question
        attempts: list[str | None] = []
        winner = 0
        for label, best, shown, seed in VOTERS:
            begun = time.perf_counter()
            if shown not in examples:  # most questions of the fast method never get here
                examples |= {"random": self.random_examples(question, db_id), "similar": self.similar_examples(question, db_id)}
                yield {"type": "examples", "examples": [{"question": e.question, "sql": e.gold_sql, "database": e.db_id} for e in examples["similar"]]}
            tables = {t.lower() for t in order[:best]} if best else None
            written = self._write(build_rag_prompt(FORMAT, path, question, [(e.question, e.gold_sql) for e in examples[shown]], tables=tables), seed)
            sql = repair(path, written, results)
            result = run_once(path, sql, results)
            attempts.append(sql)
            yield {"type": "attempt", "label": label, "sql": sql, "repaired_from": written if sql != written else None, "status": result.status,
                   "error": result.error, "n_rows": len(result.rows), "empty": is_empty(result), "seconds": time.perf_counter() - begun}
            if careful:
                winner, groups = vote(path, attempts, found_first=True, results=results)
                if decided(groups, len(VOTERS) - len(attempts), results[attempts[winner]]):
                    break
            else:
                winner, _ = first_that_finds(path, attempts, results)
                if result.status == "ok" and not is_empty(result):
                    break
        sql, result = attempts[winner], results[attempts[winner]]
        agree = [i for i, other in enumerate(attempts) if same_result(results[other], result)]
        yield {"type": "answer", "sql": sql, "winner": winner, "agree": agree, "asked": len(attempts), "voters": len(VOTERS), "careful": careful,
               "used_tables": sorted(used_tables(sql)) if sql else [], "result": as_table(result), "seconds": time.perf_counter() - start}


def all_databases() -> list[str]:
    """The pool for the search: the databases of train and val, and those of dev once the final test has been run."""
    splits = ("train", "val", "dev") if (SPLITS / "dev.jsonl").exists() else ("train", "val")
    return sorted({e.db_id for split in splits for e in load_split(split)})


def load_assistant(adapter: str) -> Assistant:
    from .embed import Embedder
    from .model import Generator

    generator = Generator(adapter=ROOT / "adapters" / adapter)  # first, because it reserves the memory that is free
    return Assistant(generator, Embedder(), all_databases())

"""Find similar solved examples, and find the tables that a question is about.

Everything here works on the processor without a model. The embedding model and the re-ranker are in embed.py.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from .data import SPLITS, Example, load_split
from .schema import Table

_FUNCTION_WORDS = set(
    "a an the of in on at by to for from with and or not no is are was were be been do does did has have had how many "
    "much what which who whom whose where when why that this these those there their its it as than then all any each "
    "every some both between more most less least me my you your we our they them he she his her can could will would "
    "give show find list return tell count number total average maximum minimum".split()
)


def _stem(word: str) -> str:
    return word[:-1] if len(word) >= 4 and word.endswith("s") and not word.endswith("ss") else word


def words(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)  # petAge -> pet Age
    return [_stem(w) for w in re.findall(r"[^\W_]+", text.lower())]


class BM25:
    """Keyword search. Rare words count more, repeated words count less and less, long documents are held back."""

    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75):
        counts = [Counter(words(d)) for d in documents]
        lengths = np.array([c.total() for c in counts], float)
        self.n = len(documents)
        shorter = 1 - b + b * lengths / lengths.mean() if lengths.sum() else np.ones(self.n)
        found = defaultdict(list)  # word -> [(document, how often)]
        for i, c in enumerate(counts):
            for word, tf in c.items():
                found[word].append((i, tf))
        self.index = {}  # word -> (documents, their score for this word)
        for word, places in found.items():
            docs, tf = np.array(places).T
            idf = np.log(1 + (self.n - len(docs) + 0.5) / (len(docs) + 0.5))
            self.index[word] = docs, idf * tf * (k1 + 1) / (tf + k1 * shorter[docs])

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self.n)
        for word in words(query):
            if word in self.index:
                docs, score = self.index[word]
                total[docs] += score
        return total


def ranking(scores) -> list[int]:
    return np.argsort(-np.asarray(scores, float), kind="stable").tolist()


def fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: only the ranks count, because BM25 and cosine scores have different scales."""
    parts: dict[int, list[float]] = defaultdict(list)
    for order in rankings:
        for rank, i in enumerate(order, 1):
            parts[i].append(1 / (k + rank))
    total = {i: math.fsum(p) for i, p in parts.items()}  # fsum: equal ranks in another order are an exact tie
    return sorted(total, key=lambda i: (-total[i], i))


def mask_question(question: str, tables: tuple[Table, ...]) -> str:
    """Hide what belongs to one database, so that questions are compared by what they ask, not by their topic."""
    names = {w for t in tables for name in (t.name, *(c.name for c in t.columns)) for w in words(name)} - _FUNCTION_WORDS
    text = re.sub(r"\"[^\"]*\"|“[^”]*”|(?<!\w)'[^']*'(?!\w)", " _ ", question)
    out: list[str] = []
    start = True  # of a sentence
    for token in re.findall(r"\d+(?:[.,]\d+)+|\w+(?:['’]\w+)*|[^\w\s]", text):
        plain = words(token)
        is_name = any(w in names for w in plain) and token.lower() not in _FUNCTION_WORDS
        is_value = any(ch.isdigit() for ch in token) or (token[0].isupper() and not start and token != "I")
        if token.strip("_") == "" or is_name or is_value:
            token = "_"
        if token != "_" or not out or out[-1] != "_":
            out.append(token)
        start = token in ".?!"
    return " ".join(out)


def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return None


@lru_cache(maxsize=None)
def skeleton(sql: str) -> str:
    # Names in `…` or […] are always names. In "…" they are mostly text in Spider.
    tree = _parse(re.sub(r"`[^`]*`|\[[^\]]*\]", "x", sql))
    if tree is None:
        return " ".join(sql.lower().split())
    for alias in list(tree.find_all(exp.Alias)):
        alias.replace(alias.this)

    def simplify(node):
        if isinstance(node, exp.Column) and isinstance(node.this, exp.Star):
            return exp.Star()
        if isinstance(node, exp.Column):
            is_text = isinstance(node.this, exp.Identifier) and node.this.quoted and not node.table  # in `a.0` it is a number
            return exp.Placeholder() if is_text else exp.column("_")
        if isinstance(node, exp.Table):
            return exp.to_table("_")
        if isinstance(node, exp.Literal):
            return exp.Placeholder()
        if isinstance(node, exp.Subquery) and node.alias:
            node.set("alias", None)
        if isinstance(node, exp.TableAlias):
            return exp.TableAlias(this=exp.to_identifier("_"))
        if isinstance(node, exp.Ordered):
            node.set("desc", bool(node.args.get("desc")))
        return node

    return " ".join(tree.transform(simplify).sql("sqlite").lower().split())


def hide_names(sql: str) -> str:
    """Neutral names for tables and columns, so that a shown example gives its structure but no name to copy."""
    tree = _parse(sql)
    if tree is None:
        return sql
    own = {a.alias.lower() for kind in (exp.Alias, exp.TableAlias, exp.CTE) for a in tree.find_all(kind) if a.alias}
    own |= {a.name.lower() for a in tree.find_all(exp.TableAlias)}
    new: dict[tuple[str, str], exp.Identifier] = {}

    def rename(kind: str, name: str) -> exp.Identifier:
        if name.lower() in own:
            return exp.to_identifier(name)
        number = 1 + sum(k == kind for k, _ in new)
        return new.setdefault((kind, name.lower()), exp.to_identifier(f"{kind}{number}")).copy()

    for node in list(tree.find_all(exp.Table, bfs=False)):
        if isinstance(node.this, exp.Identifier):
            node.set("this", rename("table", node.name))
    for node in list(tree.find_all(exp.Column, bfs=False)):
        if node.table:
            node.set("table", rename("table", node.table))
        elif node.this.quoted:
            continue  # "…" is mostly text in Spider
        if not isinstance(node.this, exp.Star):
            node.set("this", rename("column", node.name))
    return tree.sql("sqlite")


def similarity(a: str, b: str) -> float:
    x, y = (Counter(re.findall(r"\w+|[^\w\s]+", s)) for s in (a, b))
    either = (x | y).total()
    return (x & y).total() / either if either else 1.0


def used_tables(sql: str) -> set[str]:
    tree = _parse(sql)
    if tree is None:
        return set()
    return {t.name.lower() for t in tree.find_all(exp.Table)} - {c.alias.lower() for c in tree.find_all(exp.CTE)}


def table_text(db_id: str, table: Table, values: dict[str, list] | None = None) -> str:
    """What the search reads about a table. `values`: example values per column."""
    database = re.sub(r"_\d+$", "", db_id)
    text = f"{database}: {table.name} ({', '.join(c.name for c in table.columns)})".replace("_", " ")
    shown = "; ".join(f"{c.replace('_', ' ')}: {', '.join(str(v)[:30] for v in vs)}" for c, vs in (values or {}).items())
    return f"{text} {shown[:900]}" if shown else text


class ExamplePool:
    """Solved examples that may be shown. Never one from the question's own database or a related one."""

    def __init__(self, examples: list[Example], families: list[list[str]], related: dict[str, list[str]] | None = None):
        """`families`: groups of related databases. `related`: for further databases, the ones they are related to."""
        self.examples = examples
        self._family = {db: frozenset(family) for family in families for db in family}
        self._family |= {db: frozenset(others) for db, others in (related or {}).items()}
        self._sql = [re.sub(r"\s", "", e.gold_sql.lower()).rstrip(";") for e in examples]

    def _is_allowed(self, i: int, db_id: str) -> bool:
        other = self.examples[i].db_id
        return other != db_id and other not in self._family.get(db_id, ())

    def allowed(self, db_id: str) -> list[int]:
        return [i for i in range(len(self.examples)) if self._is_allowed(i, db_id)]

    def pick(self, order: Iterable[int], db_id: str, n: int) -> list[int]:
        picked, seen = [], set()
        for i in order:
            if len(picked) == n:
                break
            if self._is_allowed(i, db_id) and self._sql[i] not in seen:
                seen.add(self._sql[i])
                picked.append(i)
        return picked

    def random_order(self, db_id: str, question: str) -> list[int]:
        return random.Random(f"{db_id}\n{question}").sample(range(len(self.examples)), len(self.examples))


def load_pool() -> ExamplePool:
    families = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))["families"]
    dev = SPLITS / "manifest_dev.json"
    if (SPLITS / "dev.jsonl").exists() and not dev.exists():
        raise FileNotFoundError(f"{dev} is missing, so relatives of the dev databases would not be left out")
    related = json.loads(dev.read_text(encoding="utf-8"))["related_databases"] if dev.exists() else {}
    return ExamplePool(load_split("train"), families, related)

"""Choose validation databases: whole families of related databases only, balanced against the training data."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from itertools import combinations

from .executor import execute

MAX_VAL_FAMILY = 4  # a bigger family in validation would let one kind of schema dominate the score
MAX_FAMILY_SHARE = 0.10  # nor may one family hold more than this share of the validation examples
MAX_VALUE_DBS = 3  # a text value found in more databases (a country, a first name) says nothing


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def table_columns(schema: dict) -> dict[str, set[str]]:
    """Normalised column names per table, so that Artist.ArtistId and artists.id look the same."""
    names = [_norm(t).rstrip("s") for t in schema["table_names_original"]]
    tables = defaultdict(set)
    for table_index, column in schema["column_names_original"]:
        if table_index >= 0:
            table, column = names[table_index], _norm(column)
            tables[table].add("id" if column in (f"{table}id", f"{table}sid") else column)
    return dict(tables)


def share_a_table(a: dict[str, set[str]], b: dict[str, set[str]]) -> bool:
    """Same table name: 3 or more common columns, at least half. Other name: 5 or more, at least 80%."""
    for name_a, cols_a in a.items():
        for name_b, cols_b in b.items():
            common = len(cols_a & cols_b)
            least, overlap = (3, 0.5) if name_a == name_b else (5, 0.8)
            if common >= least and common / len(cols_a | cols_b) >= overlap:
                return True
    return False


def text_values(path, schema: dict, limit: int = 5000) -> dict[str, set[str]]:
    """Distinct text values of 5 or more characters for each column of a database."""
    out = {}
    for table_index, column in schema["column_names_original"]:
        if table_index < 0:
            continue
        table = schema["table_names_original"][table_index]
        result = execute(
            path,
            f'SELECT DISTINCT "{column}" FROM "{table}" '
            f'WHERE typeof("{column}") = \'text\' AND length("{column}") >= 5 LIMIT {limit}',
        )
        if result.status != "ok":
            raise RuntimeError(f"{path}: {result.error}")
        if result.rows:
            out[f"{table}.{column}"] = {value.strip().lower() for (value,) in result.rows}
    return out


def content_links(values: dict[str, dict[str, set[str]]]) -> dict[tuple[str, str], str]:
    """Pairs of databases where two columns hold largely the same rare text.

    They must share 5 or more rare values: at least half of the smaller column, and a quarter of the
    larger one. Without the second condition, a table of all airports links to anything with cities.
    """
    found_in = defaultdict(set)
    for db, columns in values.items():
        for column in columns.values():
            for value in column:
                found_in[value].add(db)
    links = {}
    for a, b in combinations(sorted(values), 2):
        rare = {v for c in values[a].values() for v in c if b in found_in[v] and len(found_in[v]) <= MAX_VALUE_DBS}
        if len(rare) < 5:
            continue
        for name_a, col_a in values[a].items():
            for name_b, col_b in values[b].items():
                common = len(col_a & col_b & rare)
                small, large = sorted((len(col_a), len(col_b)))
                if common >= 5 and common >= small / 2 and common >= large / 4:
                    links.setdefault((a, b), f"{common} shared values in {name_a} and {name_b}")
    return links


def schema_links(schemas: list[dict]) -> dict[tuple[str, str], str]:
    tables = {s["db_id"]: table_columns(s) for s in schemas}
    return {
        (a, b): "similar table" for a, b in combinations(sorted(tables), 2) if share_a_table(tables[a], tables[b])
    }


def group_families(dbs, links) -> list[list[str]]:
    """Databases that are linked, directly or through a chain of others."""
    family = {db: {db} for db in dbs}
    for a, b in links:
        if family[a] is not family[b]:
            family[a] |= family[b]
            for db in family[b]:
                family[db] = family[a]
    return [list(f) for f in sorted({tuple(sorted(f)) for f in family.values()})]


def _shares(counts: Counter) -> dict:
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def _distance(a: Counter, b: Counter) -> float:
    """Total variation distance: 0 for identical distributions, 1 for disjoint ones."""
    pa, pb = _shares(a), _shares(b)
    return sum(abs(pa.get(k, 0) - pb.get(k, 0)) for k in pa.keys() | pb.keys()) / 2


def size_bucket(n_tables: int) -> str:
    return "2-3" if n_tables <= 3 else "4-6" if n_tables <= 6 else "7+"


def choose_val_dbs(
    examples: list[dict],
    schemas: list[dict],
    families: list[list[str]],
    seed: int,
    n_dbs: int = 20,
    size_range: tuple[int, int] = (950, 1050),
    n_candidates: int = 20_000,
) -> tuple[set[str], dict]:
    """Draw random groups of families; keep the one closest to the full data in difficulty and schema size.

    No model output is involved, so choosing the best of many draws cannot favour any method.
    """
    buckets = {s["db_id"]: size_bucket(len(s["table_names_original"])) for s in schemas}
    hardness_by_db = defaultdict(Counter)
    for ex in examples:
        hardness_by_db[ex["db_id"]][ex["hardness"]] += 1
    n_by_db = {db: sum(c.values()) for db, c in hardness_by_db.items()}
    families = [f for f in families if len(f) <= MAX_VAL_FAMILY and all(db in n_by_db for db in f)]
    all_hardness = sum(hardness_by_db.values(), Counter())
    all_sizes = Counter()
    for db, n in n_by_db.items():
        all_sizes[buckets[db]] += n

    rng = random.Random(seed)
    best = None
    eligible = 0
    for _ in range(n_candidates):
        chosen: list[str] = []
        largest = 0
        for fam in rng.sample(families, len(families)):
            if len(chosen) + len(fam) <= n_dbs:
                chosen.extend(fam)
                largest = max(largest, sum(n_by_db[db] for db in fam))
            if len(chosen) == n_dbs:
                break
        size = sum(n_by_db[db] for db in chosen)
        if not size_range[0] <= size <= size_range[1] or largest > MAX_FAMILY_SHARE * size:
            continue
        eligible += 1
        sizes = Counter()
        for db in chosen:
            sizes[buckets[db]] += n_by_db[db]
        d_hard = _distance(sum((hardness_by_db[db] for db in chosen), Counter()), all_hardness)
        d_size = _distance(sizes, all_sizes)
        if best is None or d_hard + d_size < best[0]:
            best = (d_hard + d_size, sorted(chosen), d_hard, d_size)
    if best is None:
        raise ValueError("no candidate split has the requested size")
    info = {"candidates": n_candidates, "eligible_candidates": eligible, "hardness_distance": best[2], "schema_size_distance": best[3]}
    return set(best[1]), info

"""Retrieval of examples, rules 1 to 11 of the contract. The leakage rule is also checked on the real splits."""
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from querylift.data import RAW, SPLITS, Example, db_path, load_split
from querylift.retrieval import (BM25, ExamplePool, fuse, load_pool, mask_question, ranking, similarity, skeleton,
                                 table_text, used_tables, words)
from querylift.schema import Column, Table, read_schema


def table(name, *columns):
    return Table(name, tuple(Column(c, "TEXT") for c in columns), (), (), "")


# Rule 1: words

@pytest.mark.parametrize("text, expected", [
    ("petAge", ["pet", "age"]), ("pet_age", ["pet", "age"]), ("PetAge", ["pet", "age"]), ("PET_AGE", ["pet", "age"]),
    ("How many singers are there?", ["how", "many", "singer", "are", "there"]),
    ("the singer's name, (or age)", ["the", "singer", "s", "name", "or", "age"]),
    ("class Address", ["class", "address"]), ("cats gas is as", ["cat", "gas", "is", "as"]), ("SINGERS", ["singer"]),
    ("older than 56 in 2014", ["older", "than", "56", "in", "2014"]), ("a-b/c.d", ["a", "b", "c", "d"]),
    ("a a b a", ["a", "a", "b", "a"]), ("são paulo", ["são", "paulo"]),
    ("", []), (" _ ?! ", []),
])
def test_words(text, expected):
    assert words(text) == expected


# Rule 2: BM25

VOCABULARY = ["pet", "dog", "age", "year", "name"]  # words() leaves these alone
texts = st.lists(st.sampled_from(VOCABULARY), min_size=1, max_size=7).map(" ".join)


def own_bm25(documents, query, k1=1.2, b=0.75):
    split = [d.split() for d in documents]
    mean = sum(map(len, split)) / len(split)
    result = []
    for doc in split:
        total = 0.0
        for word in query.split():
            df, tf = sum(word in d for d in split), doc.count(word)
            if tf:
                idf = math.log(1 + (len(split) - df + 0.5) / (df + 0.5))
                total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / mean))
        result.append(total)
    return result


@settings(deadline=None)
@given(st.lists(texts, min_size=1, max_size=6), texts, st.sampled_from([{}, {"k1": 2.0, "b": 0.3}, {"b": 0.0}]))
def test_bm25_equals_the_formula(documents, query, options):
    scores = BM25(documents, **options).scores(query)
    assert isinstance(scores, np.ndarray) and scores.shape == (len(documents),)
    assert scores == pytest.approx(own_bm25(documents, query, **options), abs=1e-9)


def test_bm25_with_empty_documents():
    assert list(BM25(["", "", "pet dog age pet"]).scores("pet")) == pytest.approx(own_bm25(["", "", "pet dog age pet"], "pet"))


def test_bm25_when_the_mean_length_is_below_one():
    assert list(BM25(["", "pet"]).scores("pet")) == pytest.approx(own_bm25(["", "pet"], "pet"))


def test_bm25_uses_words_and_ignores_unknown_ones():
    bm25 = BM25(["pet_age of Dogs", "singer"])
    assert list(bm25.scores("dog PetAge zebra")) == pytest.approx(own_bm25(["pet age of dog", "singer"], "dog pet age"))
    assert bm25.scores("dog dog")[0] == pytest.approx(2 * bm25.scores("dog")[0])
    assert list(bm25.scores("zebra")) == list(bm25.scores("")) == [0, 0]


@pytest.mark.parametrize("documents", [[], [""], ["", " ?"]])
def test_bm25_without_any_words(documents):
    assert list(BM25(documents).scores("pet age")) == [0] * len(documents)


# Rules 3 and 4: ranking and fusion

@given(st.lists(st.sampled_from([0.0, -1.5, 0.25, 3.0, 7.0]), max_size=30))
def test_ranking(scores):
    expected = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    assert list(ranking(scores)) == list(ranking(np.array(scores))) == expected


# With two rankings, floats and fractions always agree on ties. The test after this one covers four.
rankings = st.lists(st.lists(st.integers(0, 7), unique=True, max_size=8), max_size=2)


def own_fuse(lists, k):
    total = Counter()
    for one in lists:
        for rank, position in enumerate(one, start=1):
            total[position] += Fraction(1, k + rank)
    return sorted(total, key=lambda p: (-total[p], p))


@settings(max_examples=300, deadline=None)
@given(rankings, st.sampled_from([60, 10]))
def test_fuse_equals_the_formula(lists, k):
    assert list(fuse(lists, k)) == own_fuse(lists, k)


def test_fuse_tie_that_floats_miss():
    # 0 has the ranks 8, 1, 6, 3 and 6 has the ranks 1, 6, 3, 8: an exact tie, but floats depend on the order of adding
    lists = [[6, 7, 3, 5, 4, 2, 1, 0], [0, 7, 2, 5, 4, 6, 3, 1], [4, 6, 1, 3, 7, 0, 2, 5], [1, 0, 7, 4, 3, 2, 5, 6]]
    assert fuse(lists) == own_fuse(lists, 60) == [7, 4, 0, 6, 1, 3, 2, 5]


def test_fuse_examples():
    assert fuse([]) == fuse([[]]) == []
    assert fuse([[3, 1, 2]]) == [3, 1, 2]
    assert fuse([[5, 2], [2, 5]]) == [2, 5]  # a tie
    assert fuse([[9, 1], [8, 1]]) == [1, 8, 9]  # twice second beats once first
    assert fuse([[0, 9], [5, 9]], k=1) == [9, 0, 5]  # 2/3 beats 1/2; with ranks from 0 it would be a tie
    # k decides whether three places at the end beat one first place
    lists = [[0, 1, 2, 3, 9], [4, 5, 6, 7, 9]]
    assert fuse(lists)[0] == fuse(lists, k=60)[0] == 9 and fuse(lists, k=1)[0] == 0


# Rule 5: masking

SINGERS = (table("singer", "singer_id", "name", "petAge", "country_of_birth"), table("Concerts", "Year", "the_theme"))


def masked(question, tables=SINGERS):
    """The contract does not fix the space before punctuation."""
    return re.sub(r"\s+(?=[.?!,])", "", mask_question(question, tables))


@pytest.mark.parametrize("question, expected", [
    ("How many singers are there?", "How many _ are there?"),
    ("How many concert are there?", "How many _ are there?"),
    ("Singers older than 56?", "_ older than _?"),
    ("What is the name of the oldest one?", "What is the _ of the oldest one?"),  # `of` and `the` are in names too
    ("Show every pet that is young", "Show every _ that is young"),
    ("Which ones come from France?", "Which ones come from _?"),
    ("Which ones come from New York City?", "Which ones come from _?"),
    ("Which ones are called 'big old one'?", "Which ones are called _?"),
    ('Which ones are called "big old one"?', "Which ones are called _?"),
    ("Count them. Show all of them.", "Count them. Show all of them."),
    ("Who is there? Which ones left?", "Who is there? Which ones left?"),
    ("Which ones weigh 3.5 tons?", "Which ones weigh _ tons?"),
    ("Show the singer name please", "Show the _ please"),
    ("", ""),
])
def test_mask_question(question, expected):
    assert masked(question) == expected


def test_masking_depends_on_the_database():
    question = "How many singers are there?"
    assert masked(question, ()) == masked(question, (table("ship", "tonnage"),)) == question


@settings(deadline=None)
@given(st.text() | st.text("aA'\"_.? 1sé\n", max_size=30))
def test_masking_never_raises(question):
    assert isinstance(mask_question(question, SINGERS), str)


# Rule 6: skeletons

# {0} to {3} are columns, {t} and {u} tables, {x} and {y} their aliases, {n} a column alias, {v} and {w} constants.
TEMPLATES = [
    "SELECT {x}.{0}, count(*) FROM {t} AS {x} JOIN {u} AS {y} ON {x}.{1} = {y}.{1} GROUP BY {x}.{0} HAVING count(*) > {v}",
    "SELECT {0} FROM {t} WHERE {1} = {v} AND {2} LIKE {w} ORDER BY {3} DESC LIMIT 3",
    "SELECT {x}.{0} AS {n} FROM {t} {x} WHERE {x}.{1} IN (SELECT {2} FROM {u} WHERE {3} BETWEEN {v} AND {w})",
    "SELECT {0} FROM {t} WHERE {1} > {v} UNION SELECT {2} FROM {u} WHERE {3} != {w}",
]
name_lists = st.lists(st.sampled_from("alpha beta gamma delta omega kappa sigma lambda1 city_id Zeta".split()),
                      min_size=9, max_size=9, unique=True)
constants = st.sampled_from(["1", "2.5", "'France'", '"New York"', "'%a%'", "'O''Hare'", "''"])


def fill(template, names, v, w):
    return template.format(*names[:4], t=names[4], u=names[5], x=names[6], y=names[7], n=names[8], v=v, w=w)


@settings(deadline=None)
@given(st.sampled_from(TEMPLATES), name_lists, name_lists, constants, constants, constants, constants)
def test_skeleton_ignores_names_aliases_and_constants(template, names, others, v1, w1, v2, w2):
    a, b = fill(template, names, v1, w1), fill(template, others, v2, w2)
    assert skeleton(a) == skeleton(b)
    assert not {n.lower() for n in names} & set(re.findall(r"\w+", skeleton(a).lower()))


SAME = [
    ("SELECT name FROM singer", "select  NAME\nfrom Singer ;"),
    ("SELECT T1.name FROM singer AS T1", "SELECT name FROM singer"),
    ("SELECT T1.a FROM t AS T1 JOIN u AS T2 ON T1.b = T2.b", "SELECT t.a FROM t JOIN u ON t.b = u.b"),
    ("SELECT T1.a FROM t AS T1", "SELECT T1.a FROM t T1"),
    ("SELECT count(*) AS n FROM t", "SELECT COUNT(*) FROM t"),
    ("SELECT max(T1.a) AS n FROM t AS T1", "SELECT max(T2.b) FROM t AS T2"),
    ("SELECT a FROM t ORDER BY b ASC", "SELECT a FROM t ORDER BY b"),
    ('SELECT a FROM t WHERE b = "x"', "SELECT a FROM t WHERE b = 'x'"),
    ("SELECT a FROM t WHERE b = 5", "SELECT a FROM t WHERE b = 'x'"),
    ("SELECT a FROM t LIMIT 1", "SELECT a FROM t LIMIT 10"),
    ("SELECT `Home Town` FROM t", "SELECT a FROM t"),
]


@pytest.mark.parametrize("a, b", SAME)
def test_same_skeleton(a, b):
    assert skeleton(a) == skeleton(b)


def test_what_stays_visible_in_a_skeleton():
    text = skeleton("SELECT DISTINCT T1.*, max(a) FROM t AS T1 JOIN u ON T1.b >= u.b ORDER BY c DESC")
    assert all(part in text for part in ["distinct", "*", "max", "join", ">=", "desc"])


BASE = "SELECT a FROM t"
DIFFERENT = [
    (BASE, "SELECT * FROM t"), (BASE, "SELECT a, b FROM t"), (BASE, "SELECT DISTINCT a FROM t"),
    (BASE, "SELECT a FROM t JOIN u ON t.b = u.b"),
    ("SELECT a FROM t JOIN u ON t.b = u.b", "SELECT a FROM t JOIN u ON t.b = u.b JOIN v ON u.c = v.c"),
    (BASE, f"{BASE} ORDER BY b"), (f"{BASE} ORDER BY b", f"{BASE} ORDER BY b DESC"),
    (f"{BASE} ORDER BY b", f"{BASE} ORDER BY b LIMIT 1"), (BASE, f"{BASE} GROUP BY a"),
    ("SELECT max(a) FROM t", "SELECT min(a) FROM t"), ("SELECT count(a) FROM t", "SELECT count(*) FROM t"),
    ("SELECT count(a) FROM t", "SELECT count(DISTINCT a) FROM t"),
    (f"{BASE} WHERE b = 1", f"{BASE} WHERE b > 1"), (f"{BASE} WHERE b < 1", f"{BASE} WHERE b <= 1"),
    (f"{BASE} WHERE b = 1", f"{BASE} WHERE b = c"), (f"{BASE} WHERE b = 'x'", f"{BASE} WHERE b LIKE 'x'"),
    (f"{BASE} WHERE b = 1 AND c = 1", f"{BASE} WHERE b = 1 OR c = 1"),
    (f"{BASE} WHERE b IN (SELECT c FROM u)", f"{BASE} WHERE b NOT IN (SELECT c FROM u)"),
    (f"{BASE} UNION SELECT b FROM u", f"{BASE} INTERSECT SELECT b FROM u"),
    (f"{BASE} GROUP BY a", f"{BASE} GROUP BY a HAVING count(*) > 1"),
]


@pytest.mark.parametrize("a, b", DIFFERENT)
def test_different_skeletons(a, b):
    assert skeleton(a) != skeleton(b)
    assert similarity(skeleton(a), skeleton(b)) < 1


@pytest.mark.parametrize("sql, expected", [
    ("SELECT  A FROM\n\tWHERE ((", "select a from where (("), ("SELECT 'Abc  FROM T", "select 'abc from t"), ("", ""),
])
def test_skeleton_of_sql_that_cannot_be_parsed(sql, expected):
    assert skeleton(sql) == expected
    assert used_tables(sql) == set()


@settings(deadline=None)
@given(st.text(max_size=30) | st.lists(st.sampled_from("SELECT FROM ( ) ' \" a , * WHERE ; JOIN 1 --".split())).map(" ".join))
@example("A.0")  # a number in the place of a column name
def test_any_text_is_accepted(sql):
    assert isinstance(skeleton(sql), str) and isinstance(used_tables(sql), set)


# Rule 7: similarity

token_lists = st.lists(st.sampled_from(["select", "from", "_", "?", "count", "where"]), max_size=8)


@given(token_lists, token_lists)
def test_similarity_is_the_jaccard_index_of_multisets(a, b):
    x, y = Counter(a), Counter(b)
    expected = (x & y).total() / (x | y).total() if a or b else 1.0
    value = similarity(" ".join(a), " ".join(b))
    assert value == pytest.approx(expected) and value == similarity(" ".join(b), " ".join(a))
    assert similarity(" ".join(a), " ".join(reversed(a))) == 1.0


# Rule 8: tables of a query

@pytest.mark.parametrize("sql, expected", [
    ("SELECT a FROM Singer", {"singer"}), ('SELECT a FROM "Home Town"', {"home town"}),
    ("SELECT T1.a FROM Singer AS T1 JOIN concert AS T2 ON T1.b = T2.b", {"singer", "concert"}),
    ("SELECT a FROM t WHERE b IN (SELECT b FROM u) UNION SELECT a FROM v", {"t", "u", "v"}),
    ("SELECT a FROM (SELECT a FROM t) AS x", {"t"}), ("WITH X AS (SELECT a FROM t) SELECT a FROM x JOIN u", {"t", "u"}),
    ("SELECT 1", set()),
])
def test_used_tables(sql, expected):
    assert used_tables(sql) == expected


# Rule 9: a table as text

@pytest.mark.parametrize("db_id, expected", [
    ("flight_1", "flight: air port (id, home town)"), ("concert_singer", "concert singer: air port (id, home town)"),
    ("e_12", "e: air port (id, home town)"), ("world1", "world1: air port (id, home town)"),
])
def test_table_text(db_id, expected):
    assert table_text(db_id, table("air_port", "id", "home_town")) == expected


# Rule 10: the pool

def example(number, db_id, sql):
    return Example(f"e{number}", db_id, f"question {number}", sql, "easy", False, False)


SQL = ["SELECT a , b FROM t", "select A ,  B\nfrom T", "SELECT c FROM t", "SELECT d FROM t", "SELECT e FROM t",
       "SELECT c  FROM t", "SELECT f FROM t"]
DATABASES = ["one", "two", "two", "three", "four", "one", "five"]
POOL = ExamplePool([example(i, db, sql) for i, (db, sql) in enumerate(zip(DATABASES, SQL))],
                   [["one", "three"], ["four", "elsewhere"]])


@pytest.mark.parametrize("db_id, expected", [
    ("one", [1, 2, 4, 6]), ("three", [1, 2, 4, 6]), ("two", [0, 3, 4, 5, 6]), ("four", [0, 1, 2, 3, 5, 6]),
    ("elsewhere", [0, 1, 2, 3, 5, 6]), ("unknown", list(range(7))),
])
def test_allowed(db_id, expected):
    assert sorted(POOL.allowed(db_id)) == expected


def test_pick_examples():
    assert POOL.pick(range(7), "unknown", 3) == [0, 2, 3]  # 1 repeats the SQL of 0
    assert POOL.pick(reversed(range(7)), "unknown", 9) == [6, 5, 4, 3, 1]
    assert POOL.pick(iter([0, 5, 3, 6, 1]), "three", 1) == [6]
    assert POOL.pick([0, 1], "one", 2) == [1]  # the forbidden 0 does not use up its SQL
    assert POOL.pick([], "one", 2) == POOL.pick(range(7), "one", 0) == []


@given(st.lists(st.integers(0, 6), unique=True), st.sampled_from([*DATABASES, "elsewhere"]), st.integers(0, 8))
def test_pick_properties(order, db_id, n):
    expected, seen = [], set()
    for position in order:
        key = re.sub(r"\s", "", SQL[position]).lower()
        if position in POOL.allowed(db_id) and key not in seen and len(expected) < n:
            seen.add(key)
            expected.append(position)
    assert POOL.pick(order, db_id, n) == expected


BIG_POOL = "ExamplePool([Example(str(i), 'd', 'q', str(i), 'easy', False, False) for i in range(50)], [])"


def test_random_order():
    pool = eval(BIG_POOL)
    random.seed(1)
    order = pool.random_order("db", "Who?")
    random.seed(2)
    assert order == pool.random_order("db", "Who?") == eval(BIG_POOL).random_order("db", "Who?")
    assert sorted(order) == list(range(50))
    others = [pool.random_order("db", "Why?"), pool.random_order("other", "Who?"), list(range(50))]
    assert all(order != other for other in others)


def test_random_order_is_the_same_in_every_process():
    code = ("from querylift.data import Example; from querylift.retrieval import ExamplePool; "
            f"print({BIG_POOL}.random_order('db', 'Who?'))")
    outputs = [subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
                              capture_output=True, text=True, check=True).stdout for seed in "12"]
    assert outputs[0] == outputs[1] == f"{eval(BIG_POOL).random_order('db', 'Who?')}\n"


# Rules 10 and 11 on the real data

def real(test):
    missing = not (SPLITS / "manifest.json").exists()
    return pytest.mark.data(pytest.mark.skipif(missing, reason="run the data scripts first")(test))


@pytest.fixture(scope="module")
def pool():
    return load_pool()


@pytest.fixture(scope="module")
def families():
    """Database -> every database of its family, read here from the manifest and not from the code under test."""
    manifest = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))
    dbs = {e.db_id for name in ("train", "val") for e in load_split(name)}
    return {db: {db}.union(*(f for f in manifest["families"] if db in f)) for db in dbs}


@real
def test_pool_is_exactly_train(pool):
    assert pool.examples == load_split("train")
    assert not {e.db_id for e in pool.examples} & {e.db_id for e in load_split("val")}


@real
def test_no_example_of_the_own_family_is_offered(pool, families):
    assert len(families) == 140
    assert any(len(f) > 1 for f in families.values())
    for db_id, family in families.items():
        expected = [i for i, e in enumerate(pool.examples) if e.db_id not in family]
        assert sorted(pool.allowed(db_id)) == expected, db_id
        # the worst order for a leak: all examples of the own family first
        forbidden = [i for i, e in enumerate(pool.examples) if e.db_id in family]
        for order in (forbidden + expected, pool.random_order(db_id, "How many are there?")):
            picked = pool.pick(order, db_id, 8)
            assert len(picked) == 8, db_id
            assert not {pool.examples[i].db_id for i in picked} & family, db_id
            assert len({re.sub(r"\s", "", pool.examples[i].gold_sql).lower() for i in picked}) == 8
        assert pool.pick(forbidden, db_id, 8) == []


@real
@pytest.mark.skipif(not (RAW / "database").exists(), reason="run the data scripts first")
def test_gold_queries_of_train():
    tables = {}
    for e in random.Random(0).sample(load_split("train"), 500):
        if e.db_id not in tables:
            tables[e.db_id] = {t.name.lower() for t in read_schema(db_path(e.db_id))}
        used = used_tables(e.gold_sql)
        assert used and used <= tables[e.db_id], e.gold_sql
        renamed = re.sub(r"\bT(\d)\b", r"other\1", e.gold_sql, flags=re.I)
        assert skeleton(renamed) == skeleton(e.gold_sql), e.gold_sql


def test_a_database_outside_the_families_gets_no_example_of_its_relatives():
    examples = [Example(f"e{i}", db, "q", f"SELECT {i}", "easy", False, False) for i, db in enumerate(["a", "b", "c"])]
    pool = ExamplePool(examples, [["a", "b"]], {"new": ["b"]})
    assert pool.allowed("new") == [0, 2]
    assert pool.allowed("a") == [2] and pool.allowed("b") == [2] and pool.allowed("c") == [0, 1]
    assert ExamplePool(examples, [["a", "b"]]).allowed("new") == [0, 1, 2]

import math
import os
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from querylift.data import RAW, db_path, load_split
from querylift.executor import execute
from querylift.training import IGNORED, clean_sql, encode_example, learning_rate, subset, visit_order

# clean_sql

CLEANED = {
    "already clean": ("SELECT a FROM t", "SELECT a FROM t"),
    "semicolon": ("SELECT 1;", "SELECT 1"),
    "space around the semicolon": ("SELECT 1 ; \n", "SELECT 1"),
    "spaces, tabs and newlines": ("  SELECT  a ,\tb\r\nFROM\n\n t\t", "SELECT a , b FROM t"),
    "lower case": ("select a FROM t", "SELECT a FROM t"),
    "mixed case after a newline": ("\nSeLeCt a FROM t", "SELECT a FROM t"),
    "only the first select": ("select a FROM (select b FROM t)", "SELECT a FROM (select b FROM t)"),
    "no space after select": ("select*FROM t", "SELECT*FROM t"),
    "first word only begins like select": ("selected", "selected"),
    "other first word": ("with x AS (select 1) select * FROM x", "with x AS (select 1) select * FROM x"),
    "spaces in quotes": ("SELECT  'a  b',  \"c \t d\",  `e\n f`", "SELECT 'a  b', \"c \t d\", `e\n f`"),
    "doubled quotes": ("SELECT  'it''s  ok',  \"a\"\"  b\",  `c``  d`", "SELECT 'it''s  ok', \"a\"\"  b\", `c``  d`"),
    "text of one quote": ("SELECT  '''',  '  '", "SELECT '''', '  '"),
    "other quotes in quotes": ("SELECT  \"it's  a\",  '\"  b',  'c'", "SELECT \"it's  a\", '\"  b', 'c'"),
    "backslash does not escape": ("SELECT  'a  \\',  b,  'c  d'", "SELECT 'a  \\', b, 'c  d'"),
    "semicolon in text": ("SELECT  'a;  b';", "SELECT 'a;  b'"),
    "text that ends in a semicolon": ("SELECT 'a;'", "SELECT 'a;'"),
    "text that ends in a semicolon and spaces": ("SELECT 'a ;  ' ;", "SELECT 'a ;  '"),
    "select in text": ("SELECT  'select  1'", "SELECT 'select  1'"),
}


@pytest.mark.parametrize("sql, cleaned", CLEANED.values(), ids=CLEANED)
def test_clean_sql(sql, cleaned):
    assert clean_sql(sql) == cleaned


contents = st.text("ab;'\"` \t\n\\", max_size=8)
quoted = st.tuples(st.sampled_from("'\"`"), contents).map(lambda x: x[0] + x[1].replace(x[0], x[0] * 2) + x[0])
spaces = st.text(" \t\r\n", min_size=1, max_size=3)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(parts=st.lists(st.tuples(spaces, quoted | st.sampled_from(["a", ",", "(", "select", "="])), max_size=8),
       first=st.sampled_from(["SELECT", "select", "Select"]), end=st.sampled_from(["", ";", " ;", "\n;\n", " "]))
def test_clean_sql_changes_only_what_is_outside_quotes(parts, first, end):
    cleaned = clean_sql(first + "".join(space + part for space, part in parts) + end)
    assert cleaned == " ".join(["SELECT", *(part for _, part in parts)])
    assert clean_sql(cleaned) == cleaned


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.skipif(not (RAW / "database").exists(), reason="run the data scripts first")
def test_clean_sql_keeps_the_result_of_every_train_query():
    # Runs every query that clean_sql changes, without sampling: about 7 s.
    queries = sorted({(e.db_id, e.gold_sql) for e in load_split("train")})
    changed = [(db, sql) for db, sql in queries if clean_sql(sql) != sql]
    assert changed
    assert all(clean_sql(sql).startswith("SELECT ") for _, sql in queries)  # so encode_example accepts them all
    different = []
    for db, sql in changed:
        before, after = execute(db_path(db), sql), execute(db_path(db), clean_sql(sql))
        assert before.status == "ok"
        if (after.status, after.rows, after.truncated) != (before.status, before.rows, before.truncated):
            different.append((db, sql, after.error))
    assert not different


# encode_example


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-Coder-1.5B-Instruct", revision="2e1fd397ee46e1388853d2af2c993145b0f1098a", local_files_only=True)
    except OSError:
        pytest.skip("the tokenizer is not in the local cache")


def model_reads(tokenizer, prompt, answer_start="SELECT"):
    """The tokens of `Generator.generate`, from its own `texts`, without loading the model."""
    model = pytest.importorskip("querylift.model")
    texts = model.Generator.texts(SimpleNamespace(tokenizer=tokenizer, answer_start=answer_start), [prompt])
    return tokenizer(texts).input_ids[0]


PROMPT = "CREATE TABLE t (\n  a TEXT\n);\n\nHow many é are there?  "
QUERIES = {
    "simple": "SELECT a FROM t",
    "no space after the start": "SELECT* FROM t",
    "text": "SELECT count(*) FROM t WHERE a = 'it''s;  é'",
    "only the start": "SELECT",
}


@pytest.mark.parametrize("prompt", [PROMPT, "", "x\n"], ids=["schema", "empty", "newline at the end"])
@pytest.mark.parametrize("sql", QUERIES.values(), ids=QUERIES)
def test_encode_example(tokenizer, prompt, sql):
    tokens, labels = encode_example(tokenizer, prompt, sql)
    start = model_reads(tokenizer, prompt)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert tokens[:len(start)] == start
    assert tokens[len(start):] == [*tokenizer(sql.removeprefix("SELECT")).input_ids, end]
    assert labels == [IGNORED] * len(start) + tokens[len(start):]
    assert tokenizer.decode(tokens[len(start):]) == sql.removeprefix("SELECT") + "<|im_end|>"


def test_the_end_token_ends_an_answer_of_the_generator(tokenizer):
    assert encode_example(tokenizer, PROMPT, "SELECT 1")[0][-1] == tokenizer.eos_token_id


@pytest.mark.parametrize("answer_start", ["", "SELECT a"])
def test_encode_example_with_another_start(tokenizer, answer_start):
    tokens, labels = encode_example(tokenizer, PROMPT, "SELECT a FROM t", answer_start)
    start = model_reads(tokenizer, PROMPT, answer_start)
    assert tokens[:len(start)] == start
    assert labels == [IGNORED] * len(start) + tokens[len(start):]
    assert tokenizer.decode(tokens[len(start):-1]) == "SELECT a FROM t".removeprefix(answer_start)


@pytest.mark.parametrize("sql", ["", "select a FROM t", " SELECT a FROM t", "WITH x AS (SELECT 1) SELECT * FROM x"])
def test_encode_example_refuses_another_beginning(tokenizer, sql):
    with pytest.raises(ValueError):
        encode_example(tokenizer, PROMPT, sql)


# visit_order


@pytest.mark.parametrize("n_examples, n_visits", [(10, 30), (10, 34), (10, 7), (10, 0), (1, 3), (50, 101)])
def test_visit_order(n_examples, n_visits):
    order = visit_order(n_examples, n_visits, seed=3)
    assert len(order) == n_visits
    blocks = [order[i:i + n_examples] for i in range(0, n_visits, n_examples)]
    for block in blocks:
        assert len(set(block)) == len(block)
        assert set(block) <= set(range(n_examples))
    assert visit_order(n_examples, n_visits, seed=3) == order


def test_visit_order_changes_with_the_block_and_the_seed():
    order = visit_order(50, 200, seed=0)
    blocks = [tuple(order[i:i + 50]) for i in range(0, 200, 50)]
    assert len({*blocks, tuple(range(50))}) == 5
    assert visit_order(50, 200, seed=1) != order


# learning_rate. The contract does not say whether the first step is 0 or 1, so these tests allow both.


@pytest.mark.parametrize("n_steps, warmup", [(1, 0.03), (2, 0.03), (3, 0.5), (10, 0.03), (200, 0.03), (1000, 0.1), (5, 0.0), (4, 1.0)])
def test_learning_rate_rises_to_the_highest_and_falls(n_steps, warmup):
    rates = [learning_rate(step, n_steps, 2e-4, warmup) for step in range(n_steps + 1)]
    assert all(0 <= rate <= 2e-4 for rate in rates)
    assert max(rates) == pytest.approx(2e-4)
    peak = rates.index(max(rates))
    assert abs(peak - max(1, warmup * n_steps)) <= 1
    assert rates[:peak + 1] == sorted(rates[:peak + 1])
    assert rates[peak:] == sorted(rates[peak:], reverse=True)


def test_learning_rate_has_a_linear_and_a_cosine_part():
    n, warm = 10_000, 300
    rates = [learning_rate(step, n, 1.0) for step in range(n)]
    for step in range(0, n, 50):
        expected = step / warm if step < warm else (1 + math.cos(math.pi * (step - warm) / (n - warm))) / 2
        assert rates[step] == pytest.approx(expected, abs=0.005)
    assert rates[-1] < 1e-5


# subset

IDS = [f"train-{i:04}" for i in range(200)]


def test_subset_does_not_depend_on_the_order():
    chosen = subset(IDS, 20)
    assert len(chosen) == len(set(chosen)) == 20 and set(chosen) <= set(IDS)
    assert subset(IDS[::-1], 20) == subset(IDS[77:] + IDS[:77], 20) == chosen


@pytest.mark.parametrize("seed", range(5))
def test_smaller_subsets_are_in_larger_ones(seed):
    subsets = [set(subset(IDS, size, seed)) for size in range(201)]
    assert [len(s) for s in subsets] == list(range(201))
    assert all(small < large for small, large in zip(subsets, subsets[1:]))


def test_subset_changes_with_the_seed_and_leaves_the_input_alone():
    ids = IDS.copy()
    assert set(subset(ids, 20, seed=0)) != set(subset(ids, 20, seed=1))
    assert ids == IDS


def test_subset_larger_than_the_list_is_the_whole_list():
    assert sorted(subset(IDS, 1000)) == IDS

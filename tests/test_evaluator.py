import _thread
import copy
import inspect
import itertools
import random
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import FrozenInstanceError
from math import inf
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from querylift.evaluator import (
    Comparison,
    GoldQueryError,
    Score,
    compare_results,
    has_top_level_order_by,
    score_prediction,
)
from querylift.executor import execute

both_orders = pytest.mark.parametrize("ordered", [False, True], ids=["unordered", "ordered"])


def compare(gold, pred, ordered, n_gold=None, n_pred=None):
    n_gold = len(gold[0]) if n_gold is None else n_gold
    n_pred = len(pred[0]) if n_pred is None else n_pred
    result = compare_results(gold, pred, n_gold, n_pred, ordered)
    assert isinstance(result, Comparison)
    assert isinstance(result.equal, bool)
    return result.equal, result.reason


MATCH = (True, "match")
PERMUTED = (True, "match_permuted")


# --- has_top_level_order_by ---------------------------------------------------

TOP_LEVEL = {
    "plain": "SELECT x FROM t ORDER BY x",
    "lower case": "select x from t order by x",
    "mixed case": "SELECT x FROM t OrDeR bY x",
    "desc limit": "SELECT x FROM t ORDER BY x DESC LIMIT 1 OFFSET 0",
    "trailing semicolon": "SELECT x FROM t ORDER BY x ; ",
    "trailing comment": "SELECT x FROM t ORDER BY x -- done",
    "leading comment": "/* q1 */ -- q2\nSELECT x FROM t ORDER BY x",
    "newline between": "SELECT x FROM t ORDER\nBY x",
    "crlf between": "SELECT x FROM t\r\nORDER\r\nBY\r\nx",
    "tabs and spaces between": "SELECT x FROM t\tORDER \t  BY\tx",
    "form feed between": "SELECT x FROM t ORDER\fBY x",
    "block comment between": "SELECT x FROM t ORDER/**/BY x",
    "spaced block comment between": "SELECT x FROM t ORDER /* by ( */ BY x",
    "line comment between": "SELECT x FROM t ORDER -- it's (\n BY x",
    "several comments between": "SELECT x FROM t ORDER /* a */ -- b\n /* c */ BY x",
    "parenthesised key": "SELECT x FROM t ORDER BY(x)",
    "quoted key without space": 'SELECT x FROM t ORDER BY"x"',
    "bracketed key without space": "SELECT x FROM t ORDER BY[x]",
    "directly after paren": "SELECT x FROM (SELECT x FROM t)ORDER BY x",
    "directly after string": "SELECT x FROM t WHERE y <> 'a'ORDER BY x",
    "directly after quoted name": 'SELECT x FROM "t"ORDER BY x',
    "directly after comment": "SELECT x FROM t/* c */ORDER BY x",
    "after group by": "SELECT x, count(*) FROM t GROUP BY x HAVING count(*) > 0 ORDER BY count(*)",
    "after union": "SELECT x FROM t UNION SELECT y FROM t ORDER BY 1",
    "after union all": "SELECT x FROM t UNION ALL SELECT y FROM t ORDER BY 1",
    "after intersect": "SELECT x FROM t INTERSECT SELECT y FROM t ORDER BY x",
    "after except": "SELECT x FROM t EXCEPT SELECT y FROM t ORDER BY x",
    "after cte": "WITH c AS (SELECT x FROM t) SELECT x FROM c ORDER BY x",
    "cte and outer": "WITH c AS (SELECT x FROM t ORDER BY x) SELECT x FROM c ORDER BY x",
    "subquery and outer": "SELECT x FROM (SELECT x FROM t ORDER BY x LIMIT 3) ORDER BY x DESC",
    "over and outer": "SELECT rank() OVER (ORDER BY x) FROM t ORDER BY 1",
    "subquery in key": "SELECT x FROM t ORDER BY (SELECT max(y) FROM t), x",
    "after string with open paren": "SELECT '(' FROM t ORDER BY 1",
    "after string with doubled quote": "SELECT 'it''s (' FROM t ORDER BY 1",
    "after string ending in doubled quote": "SELECT 'its''' FROM t ORDER BY 1",
    "after empty string": "SELECT '' FROM t ORDER BY 1",
    "after string with backslash": "SELECT '\\' FROM t ORDER BY 1",
    "after string with line comment": "SELECT '--' FROM t ORDER BY 1",
    "after string with block comment": "SELECT '/*' FROM t ORDER BY 1",
    "after string with double quote": "SELECT '\"' FROM t ORDER BY 1",
    "after string with bracket": "SELECT '[' FROM t ORDER BY 1",
    "after double quoted paren": 'SELECT x AS "a(" FROM t ORDER BY 1',
    "after double quoted apostrophe": 'SELECT x AS "it\'s" FROM t ORDER BY 1',
    "after doubled double quote": 'SELECT x AS "a""(" FROM t ORDER BY 1',
    "after backquoted paren": "SELECT x AS `a(` FROM t ORDER BY 1",
    "after bracketed paren": "SELECT x AS [a(] FROM t ORDER BY 1",
    "after bracketed apostrophe": "SELECT x AS [it's] FROM t ORDER BY 1",
    "after line comment with paren": "SELECT x -- (\nFROM t ORDER BY x",
    "after line comment with apostrophe": "SELECT x -- it's\nFROM t ORDER BY x",
    "after block comment with paren": "SELECT x /* ( */ FROM t ORDER BY x",
    "after block comment with apostrophe": "SELECT x /* it's */ FROM t ORDER BY x",
    "after block comment with line comment": "SELECT x /* -- */ FROM t ORDER BY x",
    "after unnested block comment": "SELECT x /* /* */ FROM t ORDER BY x",
    "after starry block comment": "SELECT x /*** a ***/ FROM t ORDER BY x",
    "after minus": "SELECT x - -1 FROM t ORDER BY x",
    "after division": "SELECT x / 2 * 3 FROM t ORDER BY x",
    "with lookalikes": "SELECT order_by, border FROM t ORDER BY order_by",
}

NOT_TOP_LEVEL = {
    "none": "SELECT x FROM t",
    "group by": "SELECT x FROM t GROUP BY x",
    "from subquery": "SELECT x FROM (SELECT x FROM t ORDER BY x)",
    "from subquery with limit": "SELECT x FROM (SELECT x FROM t ORDER BY x LIMIT 2) AS s WHERE x > 0",
    "nested subqueries": "SELECT x FROM (SELECT x FROM (SELECT x FROM t ORDER BY x) ORDER BY x)",
    "scalar subquery": "SELECT (SELECT x FROM t ORDER BY x LIMIT 1)",
    "in subquery": "SELECT x FROM t WHERE x IN (SELECT x FROM t ORDER BY y LIMIT 1)",
    "equals subquery": "SELECT x FROM t WHERE x = (SELECT x FROM t ORDER BY y LIMIT 1)",
    "deep parens": "SELECT ((((SELECT x FROM t ORDER BY x LIMIT 1))))",
    "cte body": "WITH c AS (SELECT x FROM t ORDER BY x) SELECT x FROM c",
    "second cte body": "WITH b AS (SELECT 1), c AS (SELECT x FROM t ORDER BY x) SELECT x FROM c",
    "over": "SELECT row_number() OVER (ORDER BY x) FROM t",
    "over partition": "SELECT row_number() OVER (PARTITION BY y ORDER BY x DESC) FROM t",
    "named window": "SELECT row_number() OVER w FROM t WINDOW w AS (ORDER BY x)",
    "aggregate": "SELECT group_concat(x ORDER BY x) FROM t",
    "subqueries in union": "SELECT x FROM (SELECT x FROM t ORDER BY x) UNION SELECT y FROM (SELECT y FROM t ORDER BY y)",
    "string": "SELECT 'ORDER BY x' FROM t",
    "string after doubled quote": "SELECT 'it''s ORDER BY x' FROM t",
    "string after two doubled quotes": "SELECT ''' ORDER BY x ''' FROM t",
    "string after backslash string": "SELECT '\\', ' ORDER BY x' FROM t",
    "string in filter": "SELECT x FROM t WHERE y = ' order by '",
    "multiline string": "SELECT 'a\nORDER BY x\n' FROM t",
    "double quoted": 'SELECT x AS "ORDER BY x" FROM t',
    "double quoted after doubled quote": 'SELECT x AS "a"" ORDER BY x" FROM t',
    "double quoted after apostrophe": 'SELECT x AS "it\'s", y AS " ORDER BY x\'" FROM t',
    "backquoted": "SELECT x AS `ORDER BY x` FROM t",
    "backquoted after doubled quote": "SELECT x AS `a`` ORDER BY x` FROM t",
    "bracketed": "SELECT x AS [ORDER BY x] FROM t",
    "bracketed after apostrophe": "SELECT x AS [it's], y AS [ ORDER BY x'] FROM t",
    "line comment": "SELECT x FROM t -- ORDER BY x",
    "line comment then more": "SELECT x -- ORDER BY x\nFROM t",
    "block comment": "SELECT x FROM t /* ORDER BY x */",
    "multiline block comment": "SELECT x FROM t /*\nORDER BY x\n*/ WHERE x > 0",
    "block comment after line marker": "SELECT x FROM t /* -- \n ORDER BY x */",
    "block comment opening with slash": "SELECT x FROM t /*/ ORDER BY x */",
    "unclosed block comment": "SELECT x FROM t /* ORDER BY x",
    "paren in string in subquery": "SELECT * FROM (SELECT ')' FROM t ORDER BY x)",
    "paren in double quotes in subquery": 'SELECT * FROM (SELECT x AS ")" FROM t ORDER BY x)',
    "paren in backquotes in subquery": "SELECT * FROM (SELECT x AS `)` FROM t ORDER BY x)",
    "paren in brackets in subquery": "SELECT * FROM (SELECT x AS [)] FROM t ORDER BY x)",
    "paren in block comment in subquery": "SELECT * FROM (SELECT x /* ) */ FROM t ORDER BY x)",
    "paren in line comment in subquery": "SELECT * FROM (SELECT x -- )\nFROM t ORDER BY x)",
    "lookalike border by_x": "SELECT border by_x FROM t",
    "lookalike border by": "SELECT border by FROM t",
    "lookalike border comment by": "SELECT border/**/by FROM t",
    "lookalike order_by": "SELECT order_by FROM t",
    "lookalike _order by": "SELECT _order by FROM t",
    "lookalike dollar order by": "SELECT x$order by FROM t",
    "lookalike accented order by": "SELECT éorder by FROM t",
    "quoted order aliased by": 'SELECT "order" by FROM t',
    "bracketed order aliased by": "SELECT [order] by FROM t",
    "backquoted order aliased by": "SELECT `order` by FROM t",
}


@pytest.mark.parametrize("sql", TOP_LEVEL.values(), ids=TOP_LEVEL.keys())
def test_order_by_at_top_level(sql):
    assert has_top_level_order_by(sql) is True


@pytest.mark.parametrize("sql", NOT_TOP_LEVEL.values(), ids=NOT_TOP_LEVEL.keys())
def test_order_by_not_at_top_level(sql):
    assert has_top_level_order_by(sql) is False


HIDING_WRAPPERS = [
    "SELECT * FROM ({})",
    "WITH c AS ({}) SELECT * FROM c",
    "SELECT x FROM t WHERE x IN ({})",
    "SELECT max(x) OVER (ORDER BY ({})) FROM t",
    "SELECT 1 UNION SELECT * FROM ({})",
]
NOISE = [
    " ",
    "\n",
    "/* ( ' ORDER BY 1 */",
    " -- ) \" ORDER BY 1\n",
    " , '(' , 'it''s ORDER BY 1' ",
    ' , "a"" ORDER BY 1 )" ',
    " , `( ORDER BY 1` ",
    " , [' ORDER BY 1 )] ",
]


@settings(max_examples=100, deadline=None, database=None)
@given(
    wrappers=st.lists(st.sampled_from(HIDING_WRAPPERS), max_size=4),
    noise=st.lists(st.sampled_from(NOISE), max_size=4),
    order=st.sampled_from(["ORDER", "order", "Order"]),
    gap=st.sampled_from([" ", "\n", "\t\r\n", "/* by */", " -- (\n"]),
    outer=st.booleans(),
)
def test_order_by_is_found_only_at_the_outer_level(wrappers, noise, order, gap, outer):
    clause = f" {order}{gap}BY 1"
    sql = f"SELECT x {''.join(noise)} FROM t"
    for wrapper in wrappers:
        sql = wrapper.format(sql + clause)
    assert has_top_level_order_by(sql) is False
    assert has_top_level_order_by(sql + clause) is True
    if outer:
        assert has_top_level_order_by(f"{sql}{clause} LIMIT 5;") is True


# --- values -------------------------------------------------------------------

EQUAL_VALUES = {
    "null": (None, None),
    "int": (7, 7),
    "int and float": (1, 1.0),
    "zero and float zero": (0, 0.0),
    "zero and negative zero": (0, -0.0),
    "float zero and negative zero": (0.0, -0.0),
    "negative int and float": (-3, -3.0),
    "large int and float": (10**15, 1e15),
    "very large int and float": (10**18, 1e18),
    "float sum": (0.1 + 0.2, 0.3),
    "negative float sum": (-0.1 - 0.2, -0.3),
    "int and noisy float": (1, 1.0000000000001),
    "int and noisy float below": (3, 2.9999999999999996),
    "third at 12 digits": (1 / 3, 0.333333333333),
    "two thirds at 12 digits": (2 / 3, 0.666666666667),
    "noise in tiny float": (1e-20, 1.0000000000001e-20),
    "noise in huge float": (1e200, 1.0000000000001e200),
    "noise with many integer digits": (123456789.0123456, 123456789.0123457),
    "noise left of the decimal point": (1234567890123.25, 1234567890123.75),
    "infinity": (inf, inf),
    "negative infinity": (-inf, -inf),
    "int above 2**53": (2**53 + 1, 2**53 + 1),
    "max int": (2**63 - 1, 2**63 - 1),
    "min int": (-(2**63), -(2**63)),
    "text": ("a b", "a b"),
    "empty text": ("", ""),
    "undecodable text": ("a\udcff", "a\udcff"),
    "blob": (b"\x00\xff", b"\x00\xff"),
    "empty blob": (b"", b""),
}

DIFFERENT_VALUES = {
    "null and zero": (None, 0),
    "null and float zero": (None, 0.0),
    "null and empty text": (None, ""),
    "null and empty blob": (None, b""),
    "null and NULL text": (None, "NULL"),
    "null and None text": (None, "None"),
    "null and infinity": (None, inf),
    "ints": (1, 2),
    "ints with equal hash": (-1, -2),
    "zero and int with equal hash": (0, 2**61 - 1),
    "opposite ints": (1, -1),
    "int and fraction": (1, 1.5),
    "truncated third": (1 / 3, 0.333333),
    "12th digit": (1.0, 1.00000000001),
    "int and 12th digit": (1, 1.00000000001),
    "12th digit with integer digits": (123456.789012, 123456.789013),
    "rounding is not a tolerance": (1.0000000000049, 1.0000000000051),
    "tiny floats": (1e-20, 2e-20),
    "tiny float and zero": (1e-20, 0),
    "tiny float and float zero": (1e-300, 0.0),
    "2**53 and next": (2**53, 2**53 + 1),
    "negative 2**53 and next": (-(2**53), -(2**53) - 1),
    "max int and previous": (2**63 - 1, 2**63 - 2),
    "13 digit ints": (1234567890123, 1234567890124),
    "whole float below 2**53 is exact": (1234567890123.0, 1234567890123.0002),
    "2**53 + 1 and float": (2**53 + 1, 2.0**53),
    "int next to 1e15": (10**15 + 1, 1e15),
    "int next to 1e17": (10**17 + 1, 1e17),
    "infinities": (inf, -inf),
    "infinity and max float": (inf, 1.7976931348623157e308),
    "infinity and max int": (inf, 2**63 - 1),
    "infinity and text": (inf, "inf"),
    "int and text": (1, "1"),
    "float and text": (1.0, "1.0"),
    "zero and empty text": (0, ""),
    "zero and empty blob": (0, b""),
    "text case": ("a", "A"),
    "trailing space": ("a", "a "),
    "leading space": ("a", " a"),
    "inner space": ("a b", "a  b"),
    "trailing newline": ("a", "a\n"),
    "trailing null character": ("a", "a\x00"),
    "empty text and space": ("", " "),
    "numeric texts": ("1", "1.0"),
    "undecodable texts": ("a\udcff", "a\udcfe"),
    "blob and text": (b"a", "a"),
    "blob and its repr": (b"a", "b'a'"),
    "empty blob and empty text": (b"", ""),
    "blob and int": (b"1", 1),
    "blobs": (b"a", b"b"),
    "blob case": (b"a", b"A"),
}


@both_orders
@pytest.mark.parametrize("a, b", EQUAL_VALUES.values(), ids=EQUAL_VALUES.keys())
def test_equal_values(a, b, ordered):
    assert compare([(a,)], [(b,)], ordered) == MATCH
    assert compare([(b,)], [(a,)], ordered) == MATCH
    assert compare([(a, "k"), (b, "l")], [(b, "k"), (a, "l")], ordered) == MATCH
    assert compare([(a, "k"), (b, "l")], [("k", b), ("l", a)], ordered) == PERMUTED


@both_orders
@pytest.mark.parametrize("a, b", DIFFERENT_VALUES.values(), ids=DIFFERENT_VALUES.keys())
def test_different_values(a, b, ordered):
    assert compare([(a,)], [(b,)], ordered) == (False, "values")
    assert compare([(b,)], [(a,)], ordered) == (False, "values")
    assert compare([("k", a), ("l", a)], [("k", a), ("l", b)], ordered) == (False, "values")


@both_orders
def test_column_mixing_every_type(ordered):
    values = [None, 1, "1", b"1", 1.5, inf, "", b"", 0, -inf, "a", 2**63 - 1]
    gold = [(v,) for v in values]
    assert compare(gold, list(gold), ordered) == MATCH
    assert compare(gold, gold[::-1], ordered) == ((False, "row_order") if ordered else MATCH)


def test_equal_numbers_count_as_copies_of_one_value():
    assert compare([(1,), (1.0,)], [(1,), (1,)], False) == MATCH
    assert compare([(0.3,), (0.1 + 0.2,)], [(0.3,), (0.3,)], True) == MATCH
    assert compare([(1,), (1.0,)], [(1,)], False) == (False, "duplicates")


# --- rows, columns and reasons ------------------------------------------------

UNORDERED_CASES = {
    "same rows": ([(1, "a"), (2, "b")], [(1, "a"), (2, "b")], MATCH),
    "rows reordered": ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], MATCH),
    "same copies": ([(1,), (1,), (2,)], [(1,), (2,), (1,)], MATCH),
    "null copies": ([(None,), (None,), (0,)], [(0,), (None,), (None,)], MATCH),
    "all null rows": ([(None, None)] * 2, [(None, None)] * 2, MATCH),
    "identity preferred over permutation": ([(1, 2), (2, 1)], [(2, 1), (1, 2)], MATCH),
    "identical columns": ([(1, 1), (2, 2)], [(2, 2), (1, 1)], MATCH),
    "columns swapped": ([(1, "a"), (2, "b")], [("a", 1), ("b", 2)], PERMUTED),
    "columns swapped and rows reordered": ([(1, "a"), (2, "b")], [("b", 2), ("a", 1)], PERMUTED),
    "columns rotated": ([(1, 2, 3), (4, 5, 6)], [(3, 1, 2), (6, 4, 5)], PERMUTED),
    "columns rotated the other way": ([(1, 2, 3), (4, 5, 6)], [(2, 3, 1), (5, 6, 4)], PERMUTED),
    "null column moved": ([(None, 1), (None, 2)], [(1, None), (2, None)], PERMUTED),
    "scattered nulls moved": ([(None, 1), (2, None), (None, None)], [(1, None), (None, 2), (None, None)], PERMUTED),
    "identical columns moved": ([(1, 1, 2), (3, 3, 4)], [(1, 2, 1), (3, 4, 3)], PERMUTED),
    "same value sets permuted": (
        [(1, 2, 3), (2, 3, 1), (3, 1, 2), (1, 1, 2), (2, 2, 3), (3, 3, 1)],
        [(3, 1, 2), (1, 2, 3), (2, 3, 1), (2, 1, 1), (3, 2, 2), (1, 3, 3)],
        PERMUTED,
    ),
    "one row swapped": ([(1, 2), (3, 4)], [(2, 1), (3, 4)], (False, "values")),
    "one null row swapped": ([(None, 1), (None, 2)], [(1, None), (None, 2)], (False, "values")),
    "pairs broken up": ([(1, "a"), (2, "b")], [(1, "b"), (2, "a")], (False, "values")),
    "same value sets paired differently": ([(0, 0), (1, 1)], [(0, 1), (1, 0)], (False, "values")),
    "column pairs agree but triples do not": (
        [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)],
        [(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1)],
        (False, "values"),
    ),
    "one column used twice": ([(1, 1, 2), (3, 3, 4)], [(1, 2, 2), (3, 4, 4)], (False, "values")),
    "one column used twice in one row": ([(1, 1, 2)], [(1, 2, 2)], (False, "values")),
    "one cell differs": ([(1, 2), (3, 4)], [(1, 2), (3, 5)], (False, "values")),
    "null and zero in a wide row": ([(1, None, "a")], [(1, 0, "a")], (False, "values")),
    "extra copy": ([(1,), (2,)], [(1,), (2,), (2,)], (False, "duplicates")),
    "copies of one row": ([(1,)] * 3, [(1,)], (False, "duplicates")),
    "null copies differ": ([(None,), (None,)], [(None,)], (False, "duplicates")),
    "same count but other multiplicities": ([(1,), (1,), (2,)], [(1,), (2,), (2,)], (False, "duplicates")),
    "same count but other null multiplicities": (
        [(None,), (None,), (0,)],
        [(None,), (0,), (0,)],
        (False, "duplicates"),
    ),
    "duplicates across a permutation": ([(1, "a"), (2, "b")], [("a", 1), ("b", 2), ("b", 2)], (False, "duplicates")),
    "other multiplicities across a permutation": (
        [(1, "a"), (1, "a"), (2, "b")],
        [("a", 1), ("b", 2), ("b", 2)],
        (False, "duplicates"),
    ),
    "duplicates need one permutation for all rows": (
        [(1, 2), (1, 2), (3, 4)],
        [(2, 1), (3, 4), (3, 4)],
        (False, "values"),
    ),
    "extra row and no single permutation": ([(1, 2), (3, 4)], [(2, 1), (3, 4), (3, 4)], (False, "row_count")),
    "missing row": ([(1,), (2,), (3,)], [(1,), (2,)], (False, "row_count")),
    "other rows and other count": ([(1,), (2,)], [(8,), (9,), (10,)], (False, "row_count")),
    "duplicate and other value": ([(1,), (1,)], [(1,), (1,), (2,)], (False, "row_count")),
}

ORDERED_CASES = {
    "same rows": ([(1, "a"), (2, "b")], [(1, "a"), (2, "b")], MATCH),
    "same copies in place": ([(1,), (None,), (1,)], [(1,), (None,), (1,)], MATCH),
    "identical columns": ([(1, 1), (2, 2)], [(1, 1), (2, 2)], MATCH),
    "columns swapped": ([(1, "a"), (2, "b")], [("a", 1), ("b", 2)], PERMUTED),
    "columns rotated": ([(1, 2, 3), (4, 5, 6)], [(3, 1, 2), (6, 4, 5)], PERMUTED),
    "null column moved": ([(None, 1), (None, 2)], [(1, None), (2, None)], PERMUTED),
    "permutation although the multisets agree": ([(1, 2), (2, 1)], [(2, 1), (1, 2)], PERMUTED),
    "rows reversed": ([(1,), (2,), (3,)], [(3,), (2,), (1,)], (False, "row_order")),
    "copies in other places": ([(1,), (1,), (2,)], [(1,), (2,), (1,)], (False, "row_order")),
    "null in another place": ([(None,), (0,)], [(0,), (None,)], (False, "row_order")),
    "rows reversed and columns swapped": ([(1, "a"), (2, "b")], [("b", 2), ("a", 1)], (False, "row_order")),
    "extra copy": ([(1,), (2,)], [(1,), (2,), (2,)], (False, "duplicates")),
    "extra copy and other order": ([(1,), (2,)], [(2,), (2,), (1,)], (False, "duplicates")),
    "same count but other multiplicities": ([(1,), (1,), (2,)], [(1,), (2,), (2,)], (False, "duplicates")),
    "duplicates across a permutation": ([(1, "a"), (2, "b")], [("b", 2), ("b", 2), ("a", 1)], (False, "duplicates")),
    "missing row": ([(1,), (2,), (3,)], [(1,), (2,)], (False, "row_count")),
    "one row swapped": ([(1, 2), (3, 4)], [(2, 1), (3, 4)], (False, "values")),
    "one cell differs": ([(1, 2), (3, 4)], [(1, 2), (3, 5)], (False, "values")),
    "other order and other value": ([(1,), (2,)], [(3,), (1,)], (False, "values")),
}


@pytest.mark.parametrize("gold, pred, expected", UNORDERED_CASES.values(), ids=UNORDERED_CASES.keys())
def test_unordered_comparison(gold, pred, expected):
    assert compare(gold, pred, False) == expected
    assert compare(pred, gold, False) == expected


@pytest.mark.parametrize("gold, pred, expected", ORDERED_CASES.values(), ids=ORDERED_CASES.keys())
def test_ordered_comparison(gold, pred, expected):
    assert compare(gold, pred, True) == expected
    assert compare(pred, gold, True) == expected


@both_orders
@pytest.mark.parametrize(
    "gold, pred, n_gold, n_pred",
    [
        ([], [], 1, 2),
        ([], [(1, 2)], 1, 2),
        ([(1,)], [(1, 1)], 1, 2),
        ([(1, None)], [(1,)], 2, 1),
        ([(1,), (2,)], [(1, 2)], 1, 2),
        ([(1,), (1,)], [(1, 1)], 1, 2),
        ([(1, 2, 3), (4, 5, 6)], [(1, 2)], 3, 2),
    ],
    ids=["both empty", "one empty", "column repeated", "null column missing", "transposed", "copies", "fewer rows too"],
)
def test_column_count_comes_first(gold, pred, n_gold, n_pred, ordered):
    assert compare(gold, pred, ordered, n_gold, n_pred) == (False, "column_count")
    assert compare(pred, gold, ordered, n_pred, n_gold) == (False, "column_count")


@both_orders
@pytest.mark.parametrize("n_cols", [1, 3, 30])
def test_both_empty_with_equal_column_counts(n_cols, ordered):
    assert compare([], [], ordered, n_cols, n_cols) == MATCH


@both_orders
@pytest.mark.parametrize("rows", [[(1, 2)], [(None, None)], [(0, "")] * 3], ids=["values", "nulls", "copies"])
def test_one_empty(rows, ordered):
    assert compare([], rows, ordered, 2, 2) == (False, "row_count")
    assert compare(rows, [], ordered, 2, 2) == (False, "row_count")


@both_orders
@pytest.mark.parametrize(
    "gold, pred",
    [
        ([(1, 0.1 + 0.2, None), (2, b"x", "b")], [(0.3, None, 1), (b"x", "b", 2.0)]),
        ([(1, 2), (3, 4), (3, 4)], [(4, 3), (2, 1), (2, 1)]),
        ([(2, "b"), (1, "a")], [("a", 1.0), ("b", 2)]),
        ([(1, 2)], []),
    ],
    ids=["permuted", "duplicates", "reordered", "one empty"],
)
def test_inputs_are_not_modified(gold, pred, ordered):
    before = repr((gold, pred))
    snapshot = copy.deepcopy((gold, pred))
    compare_results(gold, pred, len(gold[0]), len(gold[0]), ordered)
    assert (gold, pred) == snapshot
    assert repr((gold, pred)) == before


def test_comparison_and_score_are_frozen(db):
    comparison = compare_results([(1,)], [(1,)], 1, 1, False)
    with pytest.raises(FrozenInstanceError):
        comparison.equal = False
    score = score_prediction(db, "SELECT 1", "SELECT 1")
    with pytest.raises(FrozenInstanceError):
        score.correct = False


# --- agreement with a brute-force reference -----------------------------------


def canonical(value):
    if value is None:
        return ("null",)
    if isinstance(value, bytes):
        return ("blob", value)
    if isinstance(value, str):
        return ("text", value)
    if isinstance(value, float) and abs(value) != inf:
        value = float(f"{value:.11e}")
    return ("number", value)


def reference(gold, pred, n_gold, n_pred, ordered):
    if n_gold != n_pred:
        return False, "column_count"
    gold = [tuple(map(canonical, row)) for row in gold]
    pred = [tuple(map(canonical, row)) for row in pred]
    candidates = [
        [tuple(row[i] for i in order) for row in pred] for order in itertools.permutations(range(n_gold))
    ]

    view = list if ordered else Counter
    if view(gold) == view(candidates[0]):
        return MATCH
    if any(view(gold) == view(rows) for rows in candidates):
        return PERMUTED
    if ordered and any(Counter(gold) == Counter(rows) for rows in candidates):
        return False, "row_order"
    if any(set(gold) == set(rows) for rows in candidates):
        return False, "duplicates"
    if len(gold) != len(pred):
        return False, "row_count"
    return False, "values"


SMALL_POOL = [None, 0, 1, 1.0, 2, "", "1", "a"]
WIDE_POOL = SMALL_POOL + [-1, -2, 0.1 + 0.2, 0.3, 1 / 3, 0.333333, 2**53, 2**53 + 1, inf, -inf, b"", b"1", "A", "NULL"]


@st.composite
def tables(draw, n_cols=None, pool=SMALL_POOL, min_rows=0, max_rows=5):
    n_cols = n_cols or draw(st.sampled_from([1, 2, 3, 4]))
    values = draw(st.lists(st.sampled_from(pool), min_size=2, max_size=4, unique_by=repr))
    row = st.tuples(*[st.sampled_from(values)] * n_cols)
    return draw(st.lists(row, min_size=min_rows, max_size=max_rows)), n_cols


def permute(rows, order):
    return [tuple(row[i] for i in order) for row in rows]


@st.composite
def table_pairs(draw, pool=SMALL_POOL):
    if draw(st.sampled_from([False, False, False, True])):
        gold, n_gold = draw(tables(pool=pool))
        pred, n_pred = draw(tables(n_cols=draw(st.sampled_from([n_gold, None])), pool=pool))
        return gold, pred, n_gold, n_pred
    gold, n_gold = draw(tables(pool=pool, min_rows=2))
    pred = list(gold)
    changes = st.sampled_from(["columns", "rows", "copy", "replace row", "drop", "cell", "one row's cells"])
    for change in draw(st.lists(changes, min_size=1, max_size=3)):
        if change == "columns":
            pred = permute(pred, draw(st.permutations(range(n_gold))))
        elif change == "rows":
            pred = draw(st.permutations(pred))
        elif pred:
            i = draw(st.integers(0, len(pred) - 1))
            if change == "copy":
                pred.insert(draw(st.integers(0, len(pred))), pred[i])
            elif change == "replace row":
                pred[i] = draw(st.sampled_from(pred))
            elif change == "drop":
                del pred[i]
            elif change == "cell":
                row = list(pred[i])
                row[draw(st.integers(0, n_gold - 1))] = draw(st.sampled_from(pool))
                pred[i] = tuple(row)
            else:
                pred[i] = tuple(draw(st.permutations(pred[i])))
    return gold, pred, n_gold, n_gold


def property_test(max_examples):
    return settings(
        max_examples=max_examples,
        deadline=None,
        database=None,
        suppress_health_check=[HealthCheck.too_slow],
    )


@property_test(200)
@given(pair=table_pairs(), ordered=st.booleans())
def test_agrees_with_reference(pair, ordered):
    result = compare_results(*pair, ordered)
    assert (result.equal, result.reason) == reference(*pair, ordered)


@property_test(120)
@given(pair=table_pairs(pool=WIDE_POOL), ordered=st.booleans())
def test_agrees_with_reference_on_awkward_values(pair, ordered):
    result = compare_results(*pair, ordered)
    assert (result.equal, result.reason) == reference(*pair, ordered)


@both_orders
@pytest.mark.parametrize(
    "values, n_cols, max_rows",
    [((None, 0, 1), 1, 3), ((None, 0), 2, 3), ((0, 1), 3, 2)],
    ids=["1 column", "2 columns", "3 columns"],
)
def test_agrees_with_reference_on_every_small_table(values, n_cols, max_rows, ordered):
    rows = list(itertools.product(values, repeat=n_cols))
    every_table = [list(t) for n in range(max_rows + 1) for t in itertools.product(rows, repeat=n)]
    wrong = []
    for gold, pred in itertools.combinations_with_replacement(every_table, 2):
        result = compare_results(gold, pred, n_cols, n_cols, ordered)
        expected = reference(gold, pred, n_cols, n_cols, ordered)
        if (result.equal, result.reason) != expected:
            wrong.append((gold, pred, result, expected))
    assert not wrong, f"{len(wrong)} disagreements, first: {wrong[0]}"


@property_test(100)
@given(data=st.data(), table=tables(pool=WIDE_POOL, max_rows=8))
def test_shuffling_rows_keeps_unordered_equality(data, table):
    rows, n_cols = table
    shuffled = data.draw(st.permutations(rows))
    assert compare(rows, shuffled, False, n_cols, n_cols) == MATCH


@property_test(100)
@given(data=st.data(), table=tables(pool=WIDE_POOL, max_rows=8), ordered=st.booleans())
def test_permuting_columns_keeps_equality(data, table, ordered):
    rows, n_cols = table
    permuted = permute(rows, data.draw(st.permutations(range(n_cols))))
    if not ordered:
        permuted = data.draw(st.permutations(permuted))
    assert compare_results(rows, permuted, n_cols, n_cols, ordered).equal
    assert compare_results(permuted, rows, n_cols, n_cols, ordered).equal


@property_test(100)
@given(pair=table_pairs(pool=WIDE_POOL), ordered=st.booleans())
def test_equality_is_symmetric(pair, ordered):
    gold, pred, n_gold, n_pred = pair
    forward = compare_results(gold, pred, n_gold, n_pred, ordered)
    backward = compare_results(pred, gold, n_pred, n_gold, ordered)
    assert forward.equal == backward.equal


# --- speed --------------------------------------------------------------------

TIME_LIMIT_S = 2.0
N_ROWS = 1000


def timed_compare(gold, pred, ordered):
    n_cols = len(gold[0])
    watchdog = threading.Timer(TIME_LIMIT_S + 0.5, _thread.interrupt_main)
    watchdog.start()
    start = time.perf_counter()
    try:
        result = compare_results(gold, pred, n_cols, n_cols, ordered)
        elapsed = time.perf_counter() - start
    except KeyboardInterrupt:
        pytest.fail(f"stopped after {time.perf_counter() - start:.1f} s")
    finally:
        watchdog.cancel()
    assert elapsed < TIME_LIMIT_S
    return result.equal, result.reason


def to_rows(columns):
    return list(zip(*columns, strict=True))


def distinct_columns(rng):
    return [[rng.randrange(10**6) for _ in range(N_ROWS)] for _ in range(30)]


def two_valued_columns(rng):
    return [[rng.randrange(2) for _ in range(N_ROWS)] for _ in range(30)]


def mostly_identical_columns(rng):
    return [[i % 10 for i in range(N_ROWS)] for _ in range(28)] + [rng.sample(range(N_ROWS), N_ROWS) for _ in range(2)]


def eight_arrangements_of_distinct_values(rng):
    return [rng.sample(range(N_ROWS), N_ROWS) for _ in range(8)]


def eight_arrangements_of_four_values(rng):
    return [rng.sample([i % 4 for i in range(N_ROWS)], N_ROWS) for _ in range(8)]


WIDE_TABLES = [
    pytest.param(distinct_columns, id="30 distinct columns"),
    pytest.param(two_valued_columns, id="30 two-valued columns"),
    pytest.param(mostly_identical_columns, id="30 mostly identical columns"),
    pytest.param(eight_arrangements_of_distinct_values, id="8 columns with the same distinct values"),
    pytest.param(eight_arrangements_of_four_values, id="8 columns with the same four values"),
]


@both_orders
@pytest.mark.parametrize("make_columns", WIDE_TABLES)
def test_wide_results_that_match_are_fast(make_columns, ordered):
    rng = random.Random(1)
    columns = make_columns(rng)
    gold = to_rows(columns)
    pred = to_rows(columns[::-1])
    if not ordered:
        rng.shuffle(pred)
    assert timed_compare(gold, pred, ordered) == PERMUTED


@both_orders
@pytest.mark.parametrize("make_columns", WIDE_TABLES)
def test_wide_results_that_differ_in_one_swap_are_fast(make_columns, ordered):
    rng = random.Random(2)
    columns = make_columns(rng)
    gold = to_rows(columns)
    changed = list(columns[-1])
    j = next(j for j in range(1, N_ROWS) if changed[j] != changed[0])
    changed[0], changed[j] = changed[j], changed[0]
    pred = to_rows([changed, *columns[-2::-1]])
    rng.shuffle(pred)
    assert timed_compare(gold, pred, ordered) == (False, "values")


@both_orders
def test_eight_columns_that_differ_only_when_taken_together_are_fast(ordered):
    bits = list(itertools.product([0, 1], repeat=8))
    even = [row for row in bits if sum(row) % 2 == 0] * 8
    odd = [row for row in bits if sum(row) % 2 == 1] * 8
    assert timed_compare(even, odd, ordered) == (False, "values")


# --- score_prediction ---------------------------------------------------------

INFINITE = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
GOLD = "SELECT id, name FROM people"
GOLD_ORDERED = "SELECT id, name FROM people ORDER BY id"
GOLD_EMPTY = "SELECT id, name FROM people WHERE id > 100"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "people.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        BEGIN;
        CREATE TABLE people (id INTEGER, name TEXT, score REAL);
        INSERT INTO people VALUES (1, 'Ann', 0.5), (2, 'Bob', NULL), (3, 'Cy', 2.0), (4, 'Bob', 0.1);
        CREATE TABLE vacant (a, b);
        COMMIT;
        """
    )
    connection.close()
    return path


SCORE_CASES = {
    "same query": (GOLD, GOLD, True, "match"),
    "other column names": (GOLD, "SELECT id AS x, name AS y FROM people AS p", True, "match"),
    "columns swapped": (GOLD, "SELECT name, id FROM people", True, "match_permuted"),
    "columns swapped and ordered": (GOLD_ORDERED, "SELECT name, id FROM people ORDER BY id", True, "match_permuted"),
    "order not required": (GOLD, "SELECT id, name FROM people ORDER BY id DESC", True, "match"),
    "order required and given": (GOLD_ORDERED, "SELECT id, name FROM people ORDER BY id ASC", True, "match"),
    "order required and wrong": (GOLD_ORDERED, "SELECT id, name FROM people ORDER BY id DESC", False, "row_order"),
    "gold orders only a subquery": (
        "SELECT id FROM (SELECT id FROM people ORDER BY id)",
        "SELECT id FROM people ORDER BY id DESC",
        True,
        "match",
    ),
    "gold mentions order by in a string": (
        "SELECT id, 'ORDER BY id' FROM people",
        "SELECT id, 'ORDER BY id' FROM people ORDER BY id DESC",
        True,
        "match",
    ),
    "distinct missing": ("SELECT DISTINCT name FROM people", "SELECT name FROM people", False, "duplicates"),
    "distinct added": ("SELECT name FROM people", "SELECT DISTINCT name FROM people", False, "duplicates"),
    "extra column": ("SELECT name FROM people", "SELECT name, id FROM people", False, "column_count"),
    "fewer rows": (GOLD, "SELECT id, name FROM people WHERE id < 3", False, "row_count"),
    "no rows": (GOLD, GOLD_EMPTY, False, "row_count"),
    "other column": ("SELECT name FROM people", "SELECT score FROM people", False, "values"),
    "int and real": ("SELECT 2", "SELECT 2.0", True, "match"),
    "int and text": ("SELECT 2", "SELECT '2'", False, "values"),
    "float noise": ("SELECT 0.3", "SELECT 0.1 + 0.2", True, "match"),
    "null and zero": ("SELECT NULL", "SELECT 0", False, "values"),
    "null and empty text": ("SELECT NULL", "SELECT ''", False, "values"),
    "null values": ("SELECT score FROM people WHERE id = 2", "SELECT NULL", True, "match"),
    "blob and text": ("SELECT x'61'", "SELECT 'a'", False, "values"),
    "infinities": ("SELECT 9e999", "SELECT 1e999", True, "match"),
    "opposite infinities": ("SELECT 9e999", "SELECT -9e999", False, "values"),
    "huge ints": ("SELECT 9007199254740992", "SELECT 9007199254740993", False, "values"),
    "undecodable texts": ("SELECT CAST(x'ff' AS TEXT)", "SELECT CAST(x'fe' AS TEXT)", False, "values"),
    "same undecodable text": ("SELECT CAST(x'ff' AS TEXT)", "SELECT CAST(x'ff' AS TEXT)", True, "match"),
    "semicolon and comment": (GOLD, GOLD + "; -- done", True, "match"),
}


@pytest.mark.parametrize("gold_sql, pred_sql, correct, reason", SCORE_CASES.values(), ids=SCORE_CASES.keys())
def test_score_of_predictions_that_run(db, gold_sql, pred_sql, correct, reason):
    score = score_prediction(db, gold_sql, pred_sql)
    assert isinstance(score, Score)
    assert (score.correct, score.reason) == (correct, reason)
    assert isinstance(score.correct, bool)
    assert score.pred_status == "ok"
    assert score.pred_error is None
    assert score.gold_empty is False
    assert score.ordered is ("order" in reason or gold_sql == GOLD_ORDERED)
    assert isinstance(score.exec_ms, float)
    assert score.exec_ms >= 0


FAILING = {
    "syntax error": ("SELEC id FROM people", "error"),
    "missing table": ("SELECT id FROM persons", "error"),
    "missing column": ("SELECT age FROM people", "error"),
    "two statements": ("SELECT 1; SELECT 2", "error"),
    "placeholder": ("SELECT ?", "error"),
    "prose": ("I cannot answer that.", "error"),
    "delete": ("DELETE FROM people", "forbidden"),
    "drop": ("DROP TABLE people", "forbidden"),
    "create": ("CREATE TABLE extra (a)", "forbidden"),
    "pragma": ("PRAGMA table_info(people)", "forbidden"),
    "empty": ("", "empty_query"),
    "blank": (" \n\t", "empty_query"),
    "semicolons": (";;", "empty_query"),
    "comment only": ("-- SELECT 1", "empty_query"),
    "none": (None, "empty_query"),
}


@pytest.mark.parametrize("pred_sql, status", FAILING.values(), ids=FAILING.keys())
@pytest.mark.parametrize(
    "gold_sql, gold_empty, ordered",
    [(GOLD, False, False), (GOLD_ORDERED, False, True), (GOLD_EMPTY, True, False)],
    ids=["gold", "ordered gold", "empty gold"],
)
def test_score_of_predictions_that_fail(db, gold_sql, gold_empty, ordered, pred_sql, status):
    before = db.read_bytes()
    score = score_prediction(db, gold_sql, pred_sql)
    assert score.correct is False
    assert score.reason == status
    assert score.pred_status == status
    assert isinstance(score.pred_error, str) and score.pred_error
    assert score.pred_error == execute(db, pred_sql).error
    assert score.gold_empty is gold_empty
    assert score.ordered is ordered
    assert score.exec_ms >= 0
    assert db.read_bytes() == before


def test_score_of_prediction_that_times_out(db):
    score = score_prediction(db, GOLD_ORDERED, INFINITE, timeout_s=0.3)
    assert score.correct is False
    assert score.reason == "timeout"
    assert score.pred_status == "timeout"
    assert score.pred_error
    assert score.gold_empty is False
    assert score.ordered is True
    assert 200 < score.exec_ms < 2300


@pytest.mark.parametrize(
    "gold_sql, pred_sql, correct, reason",
    [
        (GOLD_EMPTY, "SELECT a, b FROM vacant", True, "match"),
        (GOLD_EMPTY + " ORDER BY id", "SELECT a, b FROM vacant", True, "match"),
        (GOLD_EMPTY, "SELECT a FROM vacant", False, "column_count"),
        ("SELECT a FROM vacant", "SELECT a, b FROM vacant", False, "column_count"),
        (GOLD_EMPTY, GOLD, False, "row_count"),
        (GOLD_EMPTY, "SELECT id FROM people", False, "column_count"),
        (GOLD_EMPTY, "SELECT NULL, NULL", False, "row_count"),
    ],
    ids=[
        "both empty",
        "both empty and ordered",
        "both empty with fewer columns",
        "both empty with more columns",
        "only gold empty",
        "only gold empty with fewer columns",
        "null row",
    ],
)
def test_score_with_empty_gold(db, gold_sql, pred_sql, correct, reason):
    score = score_prediction(db, gold_sql, pred_sql)
    assert (score.correct, score.reason) == (correct, reason)
    assert score.pred_status == "ok"
    assert score.pred_error is None
    assert score.gold_empty is True


def test_gold_returning_a_null_row_is_not_empty(db):
    score = score_prediction(db, "SELECT max(a) FROM vacant", "SELECT NULL")
    assert score.correct is True
    assert score.gold_empty is False


@pytest.mark.parametrize("pred_sql", [GOLD, "SELECT nope", INFINITE, ""], ids=["ok", "error", "timeout", "empty"])
@pytest.mark.parametrize(
    "gold_sql",
    [FAILING[name][0] for name in ("syntax error", "missing table", "two statements", "delete", "empty", "none")],
    ids=["syntax error", "missing table", "two statements", "forbidden", "empty query", "none"],
)
def test_gold_that_fails_raises(db, gold_sql, pred_sql):
    before = db.read_bytes()
    with pytest.raises(GoldQueryError):
        score_prediction(db, gold_sql, pred_sql, timeout_s=0.1)
    assert db.read_bytes() == before


def test_gold_that_fails_raises_even_if_the_prediction_is_identical(db):
    with pytest.raises(GoldQueryError):
        score_prediction(db, "SELECT nope FROM people", "SELECT nope FROM people")


def test_gold_that_times_out_raises(db):
    with pytest.raises(GoldQueryError):
        score_prediction(db, INFINITE, GOLD, timeout_s=0.2)


@pytest.mark.parametrize(
    "pred_sql",
    [GOLD, "SELECT id, name FROM people LIMIT 3", "SELECT nope", "DROP TABLE people", None],
    ids=["identical", "not truncated", "error", "forbidden", "none"],
)
def test_truncated_gold_raises(db, pred_sql):
    with pytest.raises(GoldQueryError):
        score_prediction(db, GOLD, pred_sql, max_rows=3)


def test_gold_query_error_is_a_runtime_error():
    assert issubclass(GoldQueryError, RuntimeError)


@pytest.mark.parametrize(
    "gold_sql, pred_sql, gold_empty, ordered",
    [
        ("SELECT id FROM people WHERE id <= 3", "SELECT id FROM people", False, False),
        ("SELECT id FROM people WHERE id <= 3 ORDER BY id", "SELECT id FROM people ORDER BY id", False, True),
        ("SELECT 1", "SELECT 1 FROM people", False, False),
        ("SELECT 9", "SELECT id, name FROM people", False, False),
        (GOLD_EMPTY, GOLD, True, False),
    ],
    ids=["returned rows match", "returned rows match in order", "only copies differ", "other columns", "empty gold"],
)
def test_truncated_prediction_is_wrong(db, gold_sql, pred_sql, gold_empty, ordered):
    score = score_prediction(db, gold_sql, pred_sql, max_rows=3)
    assert score.correct is False
    assert score.reason == "row_count"
    assert score.pred_status == "ok"
    assert score.pred_error is None
    assert score.gold_empty is gold_empty
    assert score.ordered is ordered


def test_exactly_max_rows_is_not_truncated(db):
    score = score_prediction(db, GOLD, "SELECT name, id FROM people", max_rows=4)
    assert (score.correct, score.reason) == (True, "match_permuted")


@pytest.mark.parametrize("as_path", [str, Path], ids=["str", "Path"])
def test_score_accepts_str_and_path(db, as_path):
    assert score_prediction(as_path(db), GOLD, GOLD).correct is True


def test_missing_database_is_not_scored(tmp_path):
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        score_prediction(missing, "SELECT 1", "SELECT 1")
    assert not missing.exists()


def test_score_defaults():
    parameters = inspect.signature(score_prediction).parameters
    assert parameters["timeout_s"].default == 30.0
    assert parameters["max_rows"].default == 100_000

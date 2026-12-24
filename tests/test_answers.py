import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from querylift.answers import extract_sql, is_finished, sql_end

FENCE = "```"

# "¶" marks the expected end and is removed from the text.
ENDS = {
    "one statement": "SELECT 1¶;",
    "first of several": "SELECT 1¶; SELECT 2;",
    "space before it": "SELECT 1 ¶;",
    "only a semicolon": "¶;",
    "nothing": "",
    "no end": "SELECT 1",
    "inside text": "SELECT ';'¶;",
    "inside a double-quoted name": 'SELECT "a;b"¶; "',
    "inside a backtick name": "SELECT `a;b`¶; `",
    "inside a bracket name": "SELECT [a;b]¶; ]",
    "doubled quote": "SELECT 'it''s; ok'¶; '",
    "doubled double quote": 'SELECT "a""; b"¶; "',
    "doubled backtick": "SELECT `a``; b`¶; `",
    "bracket cannot be doubled": "SELECT [a]]¶; ]",
    "doubled quote at the end": "SELECT 'a;'''¶; '",
    "text of one quote": "SELECT ''''¶; '",
    "empty text": "SELECT ''¶; '",
    "backslash does not escape": "SELECT 'a\\'¶; SELECT '",
    "double quote in text": "SELECT '\"'¶; '\"'",
    "single quote in a name": "SELECT \"it's\"¶; '",
    "single quote in brackets": "SELECT [it's]¶; '",
    "empty backtick name": "SELECT ``¶; `",
    "unclosed text": "SELECT 'a; b",
    "unclosed name": 'SELECT "a; b',
    "unclosed backtick name": "SELECT `a; b",
    "unclosed bracket name": "SELECT [a; b",
    "unclosed after a doubled quote": "SELECT 'a''; b",
    "inside a line comment": "SELECT 1 -- a; b\n¶;",
    "inside a last line comment": "SELECT 1 -- a; b",
    "quote in a line comment": "SELECT 1 -- it's\n¶; '",
    "line comment without spaces": "SELECT 1--;\n¶;",
    "two line comments": "-- a;\n-- b;\nSELECT 1¶;",
    "dashes in text": "SELECT '--'¶;",
    "two minus signs apart": "SELECT 1 - -1¶;",
    "inside a block comment": "SELECT 1 /* a;\nb; */¶; */",
    "unclosed block comment": "SELECT 1 /* a; b",
    "quote in a block comment": "SELECT 1 /* it's */¶; '",
    "line comment in a block comment": "SELECT 1 /* -- */¶;\n",
    "block comment in a line comment": "SELECT 1 -- /*\n¶; */",
    "block comment in text": "SELECT '/*'¶; '*/'",
    "block comments do not nest": "SELECT 1 /* /* a; */¶; */",
    "block comment is not closed by its own star": "SELECT 1 /*/ a; */¶;",
    "divided and multiplied": "SELECT 4 / 2 * 1¶; */",
    "fence": "SELECT 1\n¶```",
    "fence, then semicolon": "SELECT 1\n¶```\nDone; bye",
    "semicolon, then fence": "SELECT 1¶;\n```",
    "fence in unclosed text": "SELECT 'a; b\n¶``` '; SELECT 2;",
    "fence in an unclosed name": 'SELECT "a; b\n¶``` ";',
    "fence in a line comment": "SELECT 1 -- a; ¶```\n;",
    "fence in a block comment": "SELECT 1 /* a; ¶``` */;",
    "fence in a backtick name": "SELECT `a; ¶```;",
    "fence at the start": "¶```sql\nSELECT 1;\n```",
    "more than three backticks": "SELECT 1\n¶`````",
    "two backticks": "SELECT 1 ``",
}


@pytest.mark.parametrize("marked", ENDS.values(), ids=ENDS)
def test_sql_end(marked):
    before, marker, after = marked.partition("¶")
    assert sql_end(before + after) == (len(before) if marker else None)


CTE = "WITH x AS (SELECT 1 AS a) SELECT a FROM x"
EXTRACTED = {
    "bare": ("SELECT 1", "SELECT 1"),
    "semicolon": ("SELECT 1;", "SELECT 1"),
    "whitespace around": ("\n  SELECT 1 ;\n ", "SELECT 1"),
    "several statements": ("SELECT 1; SELECT 2;", "SELECT 1"),
    "lower case": ("select a from t;", "select a from t"),
    "cte": (f"{CTE};", CTE),
    "cte after prose": (f"Answer: {CTE.lower()};", CTE.lower()),
    "not a query": ("DELETE FROM t; bye", "DELETE FROM t"),
    "prose only": ("I cannot answer this.", "I cannot answer this."),
    "prose before": ("The query is: SELECT 1", "SELECT 1"),
    "prose after": ("SELECT 1;\nThis returns one.", "SELECT 1"),
    "quote and semicolon in the prose before": ("Here's the query; it's -- short: SELECT a; bye", "SELECT a"),
    "words that contain a keyword": (
        "The selected rows without duplicates, notwithstanding a preselect: SELECT DISTINCT a FROM t",
        "SELECT DISTINCT a FROM t"),
    "names that contain a keyword": ("Use select_all, _select, with_x or select2: SELECT 1", "SELECT 1"),
    "no space around the keyword": ("Query:SELECT*FROM t", "SELECT*FROM t"),
    "semicolons in quotes": ("SELECT 'x;y', \"p;q\", 'it''s;' FROM t;", "SELECT 'x;y', \"p;q\", 'it''s;' FROM t"),
    "semicolons in names": ("SELECT `a;b`, [c;d] FROM t;", "SELECT `a;b`, [c;d] FROM t"),
    "semicolons in comments": ("SELECT 1 -- one; two\n+ /* a;b */ 1;", "SELECT 1 -- one; two\n+ /* a;b */ 1"),
    "unclosed text": ("SELECT 'a; b", "SELECT 'a; b"),
    "unclosed text that ends in a semicolon": ("SELECT 'a;", "SELECT 'a;"),
    "unclosed name that ends in a semicolon": ("[;", "[;"),
    "comment that ends in a semicolon": ("SELECT 1 -- a;\n", "SELECT 1 -- a;"),

    "SELECT first, then a closing fence": ("SELECT a\nFROM t\n```", "SELECT a\nFROM t"),
    "select first, then a closing fence": (" \n\tselect a FROM t\n```\n", "select a FROM t"),
    "SELECT first, then a closing fence and prose": ("SELECT a FROM t;\n```\nThis lists a; bye.", "SELECT a FROM t"),
    "SELECT first, then another block": ("SELECT 1\n```sql\nSELECT 2\n```", "SELECT 1"),
    "SELECT first, but only as prose": ("SELECT it; like this:\n```sql\nSELECT 1\n```", "SELECT it"),
    "first word only begins like SELECT": ("Selected names:\n```sql\nSELECT name FROM t\n```", "SELECT name FROM t"),

    "fence": ("```\nSELECT 1\n```", "SELECT 1"),
    "fence with sql": ("```sql\nSELECT a\nFROM t;\n```", "SELECT a\nFROM t"),
    "fence with SQLite": ("```SQLite\nSELECT 1\n```", "SELECT 1"),
    "fence with sqlite3": ("```sqlite3\nSELECT 1\n```", "SELECT 1"),
    "fence with postgresql": ("```postgresql\nSELECT 1\n```", "SELECT 1"),
    "fence with t-sql": ("```t-sql\nSELECT 1\n```", "SELECT 1"),
    "fence with a space before the language": ("``` sql\nSELECT 1\n```", "SELECT 1"),
    "fence with a space after the language": ("```sql \nSELECT 1\n```", "SELECT 1"),
    "fence with windows newlines": ("```sql\r\nSELECT a\r\nFROM t\r\n```\r\n", "SELECT a\r\nFROM t"),
    "fence on one line": ("```sql SELECT 1```", "SELECT 1"),
    "SELECT directly after the fence": ("```SELECT a\nFROM t```", "SELECT a\nFROM t"),
    "select directly after the fence": ("```select a from t```", "select a from t"),
    "SELECT alone on the fence line": ("```SELECT\na FROM t\n```", "SELECT\na FROM t"),
    "WITH directly after the fence": (f"```{CTE}```", CTE),
    "with directly after the fence": (f"```{CTE.lower()};\n```", CTE.lower()),
    "fence not closed": ("```sql\nSELECT 1", "SELECT 1"),
    "fence closed inside text": ("```sql\nSELECT 'a; b\n```\nDone.", "SELECT 'a; b"),
    "fence between prose": (
        "To select names with 'it''s; use:\n```sql\nSELECT name FROM t;\n```\nThis works with any table; enjoy.",
        "SELECT name FROM t"),
    "two fences": ("```sql\nSELECT 1\n```\nor\n```sql\nSELECT 2\n```", "SELECT 1"),
    "fence with several statements": ("```sql\nSELECT 1;\nSELECT 2;\n```", "SELECT 1"),
    "fence with a comment first": ("```sql\n-- select; with\nSELECT 1;\n```", "-- select; with\nSELECT 1"),
    "fence without a query": ("```sql\nVALUES (1);\n```", "VALUES (1)"),

    "empty": ("", None),
    "whitespace": (" \n\t ", None),
    "only a semicolon": (" ; ", None),
    "semicolon first": ("; DROP TABLE t", None),
    "only a fence": ("```", None),
    "only a fence and a language": ("```sql", None),
    "only a fence line": ("```sql\n", None),
    "empty fence": ("```sql\n```", None),
    "empty fence without language": ("```\n\n```\nSELECT 1", None),
    "fence with only a semicolon": ("```sql\n;\n```", None),
}


@pytest.mark.parametrize("text, sql", EXTRACTED.values(), ids=EXTRACTED)
def test_extract_sql(text, sql):
    assert extract_sql(text) == sql


FINISHED = {
    "semicolon": "SELECT 1;",
    "more after it": "SELECT 1; SELECT",
    "semicolon after prose": "Sure; it's this: SELECT 1;",
    "semicolon after a comment": "SELECT 1 -- a\n;",
    "semicolon in a fence": "```sql\nSELECT 1;",
    "closed fence": "```sql\nSELECT 1\n```",
    "closed fence without language": "```\nSELECT 1\n```",
    "closed fence on one line": "```SELECT 1```",
    "closed fence after prose": "Sure:\n```sql\nSELECT 1\n```",
    "closing fence after SELECT": "SELECT a FROM t\n```",
    "closing fence after whitespace and select": "\n select a FROM t ```",
    "semicolon after SELECT, before a fence": "SELECT it; like this:\n```sql\nSELECT 1",
    "fence closed inside text": "```sql\nSELECT 'a\n```",
    "empty closed fence": "```sql\n```",
}
UNFINISHED = {
    "nothing": "",
    "whitespace": " \n",
    "bare query": "SELECT a FROM t",
    "opening fence": "```",
    "opening fence and half a language": "```sq",
    "opening fence and language": "```sql",
    "opening fence line": "```sql\n",
    "opening fence after prose": "Here it is:\n```sql\n",
    "query in a fence": "```sql\nSELECT 1\n",
    "SELECT directly after the fence": "```SELECT 1",
    "two closing backticks": "```sql\nSELECT 1\n``",
    "semicolon in text": "SELECT 'a;",
    "semicolon in closed text": "```sql\nSELECT 'a;' ",
    "semicolon in a name": 'SELECT "a;',
    "semicolon in a backtick name": "SELECT `a;",
    "semicolon in a bracket name": "SELECT [a;",
    "semicolon in a line comment": "SELECT 1 -- a;",
    "semicolon in a block comment": "SELECT 1 /* a; */",
    "semicolon in the prose before SELECT": "Sure; here it is: SELECT 1",
    "semicolon in the prose before a fence": "Try this; it's short:\n```sql\nSELECT 1",
    "SELECT in the prose before a fence": "I select it; see:\n```sql\nSELECT 1",
}


@pytest.mark.parametrize("text, expected", [
    *(pytest.param(text, True, id=f"finished: {name}") for name, text in FINISHED.items()),
    *(pytest.param(text, False, id=f"unfinished: {name}") for name, text in UNFINISHED.items()),
])
def test_is_finished(text, expected):
    assert is_finished(text) is expected


@pytest.mark.parametrize("marked", [
    "```sql\nSELECT 'a;b', \"c;d\", 'it''s;' -- e; f\nFROM t¶;\n```",
    "```sql\nSELECT 'a;b' -- c; d\n¶```\nDone; bye.",
    "```SELECT 1 FROM t¶```",
    "SELECT `a;b` /* c; */ FROM t\n¶```\nDone; bye.",
    "The query is: SELECT 'it''s; ok' FROM t¶; bye",
    f"{CTE}¶; {CTE};",
], ids=["semicolon in a fence", "closing fence", "one line", "SELECT first", "prose around", "cte"])
def test_an_answer_is_finished_from_its_end_on(marked):
    before, _, after = marked.partition("¶")
    text = before + after
    complete = len(before) + (3 if after.startswith(FENCE) else 1)
    finished = [is_finished(text[:cut]) for cut in range(len(text) + 1)]
    assert finished.index(True) == complete
    assert all(finished[complete:])
    assert extract_sql(text) == extract_sql(text[:complete])


@pytest.mark.parametrize("text", [
    "'" * 30_001, '"' * 30_001, "`" * 30_001, "[" * 30_001, "(" * 30_001, "-" * 30_001, "/*" * 15_001, " " * 30_001,
    "\n" * 30_001, "SELECT " * 5_001, "SELECT '" + "''" * 15_001, "```" + "a" * 30_001, "```sql" * 5_001, "\0" * 30_001,
], ids=["quotes", "double quotes", "backticks", "brackets", "parentheses", "dashes", "comment starts", "spaces",
        "newlines", "keywords", "doubled quotes", "language", "fences", "null characters"])
def test_long_inputs(text):
    assert is_finished(text) in (True, False)
    assert sql_end(text) is None or sql_end(text) >= 0
    assert extract_sql(text) is None or FENCE not in extract_sql(text)


# Random answers

PIECES = [
    "SELECT", "select ", " WITH ", "with", "selected", "without", "sql", "a", "1", " ", "\n", "\r\n", ";", "'", "''", '"',
    '""', "`", "``", "```", "```sql\n", "[", "]", "-", "--", "/*", "*/", "\\", "é", "\0", "\ud800",
]
answers = st.lists(st.sampled_from(PIECES), max_size=14).map("".join)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(text=answers | st.text(st.characters(), max_size=60))
def test_any_text_gives_well_formed_results(text):
    end = sql_end(text)
    assert (end is None) or (type(end) is int and end >= 0 and (text[end] == ";" or text.startswith(FENCE, end)))
    assert end is not None or FENCE not in text
    assert type(is_finished(text)) is bool
    sql = extract_sql(text)
    assert sql is None or (sql and sql == sql.strip() and FENCE not in sql)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(text=answers)
def test_the_result_stops_where_the_statement_ends(text):
    sql = extract_sql(text)
    assert sql is None or sql_end(sql) is None


TOKENS = re.compile(
    r"""'(?:[^']|'')*'?|"(?:[^"]|"")*"?|`(?:[^`]|``)*`?|\[[^\]]*\]?|--[^\n]*|/\*.*?(?:\*/|\Z)|.""", re.DOTALL)
TOKEN_PIECES = ["'", '"', "`", "[", "]", ";", "; ", "--", "-", "/*", "*/", "/", "*", "\n", "```", "a"]


@settings(max_examples=400, deadline=None, derandomize=True)
@given(text=st.lists(st.sampled_from(TOKEN_PIECES), max_size=14).map("".join))
def test_sql_end_agrees_with_a_tokenizer(text):
    before_fence, fence, _ = text.partition(FENCE)
    semicolons = (m.start() for m in TOKENS.finditer(before_fence) if m[0] == ";")
    assert sql_end(text) == next(semicolons, len(before_fence) if fence else None)


@pytest.mark.parametrize("start", ["", "```sql\n", "```", "SELECT ", " \nselect "],
                         ids=["none", "fence line", "fence", "SELECT", "select"])
@settings(max_examples=80, deadline=None, derandomize=True)
@given(text=answers, more=answers)
def test_later_text_does_not_move_an_end(start, text, more):
    text = start + text
    if sql_end(text) is not None:
        assert sql_end(text + more) == sql_end(text)
    if start and is_finished(text):
        assert is_finished(text + more)
        assert extract_sql(text + more) == extract_sql(text)


literals = st.text("ab;'\"-` \n", max_size=10).filter(lambda text: FENCE not in text)
values = literals.map(lambda text: "'" + text.replace("'", "''") + "'")
names = literals.map(lambda text: '"' + text.replace('"', '""') + '"')
names |= st.text("ab;'\"-*/ \n", max_size=10).map(lambda text: f"`{text}`") | st.just("`a``;b`")
names |= st.text("ab;'\"-` \n", max_size=10).filter(lambda text: FENCE not in text).map(lambda text: f"[{text}]")
comments = st.sampled_from(["", " -- it's; \"fine\"\n", " /* it's;\n [fine */"])


@pytest.mark.parametrize("wrapper, finished", [
    ("{}", False), ("{};", True), ("{} ; SELECT 2;", True), ("It's easy; use {}; enjoy", True), ("```sql\n{}\n", False),
    ("```sql\n{}\n```", True), ("```\n{};\n```\nDone; it's easy.", True), ("```{}```", True),
    ("Don't select; use\n```SQLite\n{}\n```\nor\n```\nSELECT 2\n```", True), ("{}\n```\nDone; it's easy.", True),
], ids=["bare", "semicolon", "two statements", "prose", "open fence", "fence", "fence and prose", "one line", "two fences",
        "closing fence only"])
@settings(max_examples=40, deadline=None, derandomize=True)
@given(parts=st.lists(values | names, min_size=1, max_size=4), comment=comments)
def test_the_query_survives_any_wrapping(wrapper, finished, parts, comment):
    sql = f"SELECT {', '.join(parts)}{comment} FROM t"
    text = wrapper.replace("{}", sql)
    assert extract_sql(text) == sql
    assert is_finished(text) is finished

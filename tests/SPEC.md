# Contract for the executor and evaluator

Tests are written from this file, not from the code. If the code and this file disagree, one of them has a bug.

## `querylift.executor`

```python
@dataclass(frozen=True)
class ExecResult:
    status: str              # "ok" | "error" | "forbidden" | "timeout" | "empty_query"
    rows: list[tuple]        # [] unless status == "ok"
    columns: list[str]       # column names; [] unless status == "ok"
    truncated: bool          # True if the query had more than max_rows rows
    error: str | None        # SQLite's message (or ours); None when status == "ok"
    elapsed_ms: float        # execute + fetch time, >= 0

def execute(db_path, sql, timeout_s=30.0, max_rows=100_000) -> ExecResult
```

Rules
1. `db_path` is a `str` or `Path`. A missing file raises `FileNotFoundError`; a file that is not a SQLite database raises `sqlite3.DatabaseError`. These are our problems, never the model's, so they are not statuses. A database with an unfinished transaction next to it (a non-empty `-wal` or `-journal` file) also raises `sqlite3.DatabaseError`, because it would be read in an outdated state. A missing file must not be created. Paths containing spaces, `#`, `%` or `?` (where the OS allows them) work.
2. `sql` is a `str` or `None`; any other type is a bug in our own code and raises `TypeError`. For every str or None, `execute` never changes any file and never raises because of `sql`. That includes `None`, null characters, lone surrogates, very long strings and `?` placeholders.
3. `"empty_query"`: `sql` is None, blank, only semicolons, or only comments.
4. `"forbidden"`: anything other than reading: INSERT, UPDATE, DELETE, REPLACE, CREATE (also TEMP), DROP, ALTER, ATTACH, DETACH, PRAGMA, VACUUM (also VACUUM INTO), REINDEX, ANALYZE, EXPLAIN, BEGIN/COMMIT/SAVEPOINT, and calling `load_extension`. (If the statement is also malformed or names a missing table, `"error"` is acceptable. The essential property is that it is not `"ok"` and changes nothing.)
5. `"timeout"`: running longer than `timeout_s`, whether in execute or in fetch. It returns soon after the limit (well under 2 s late), also for a recursive CTE that never returns. (One that keeps returning rows hits rule 9 first.) The clock is checked between SQLite steps, so neither one very long function call nor the preparation of a query can be stopped early; the status is still `"timeout"` once it returns.
6. `"error"`: every other failure: syntax errors, missing tables or columns, several statements in one string, unbound placeholders.
7. One trailing semicolon, trailing whitespace and trailing comments are fine.
8. SELECT, WITH, WITH RECURSIVE, VALUES, views, joins, set operations, window functions and aggregates all work.
9. At most `max_rows` rows are returned, and fetching also stops once the text and blobs of all rows together pass 100 MB; `truncated=True` marks both cases. Exactly `max_rows` rows available means `truncated=False`; one more means `True`.
10. A query returning no rows is `"ok"` with `rows == []` and `columns` still filled in.
11. SQLite types map to Python: NULL→None, INTEGER→int, REAL→float, TEXT→str, BLOB→bytes. Text that is not valid UTF-8 does not fail, and two different byte strings stay different after decoding.
12. Double-quoted strings that match no column act as string literals (SQLite's default), because Spider's gold queries rely on it.
13. Calls are independent, and safe to make from several threads.

## `querylift.evaluator`

```python
def has_top_level_order_by(sql: str) -> bool

@dataclass(frozen=True)
class Comparison:
    equal: bool
    reason: str

def compare_results(gold_rows, pred_rows, n_gold_cols: int, n_pred_cols: int, ordered: bool) -> Comparison

class GoldQueryError(RuntimeError): ...

@dataclass(frozen=True)
class Score:
    correct: bool
    reason: str          # a Comparison reason, or the ExecResult status if the prediction did not run
    pred_status: str     # ExecResult.status of the prediction
    pred_error: str | None
    gold_empty: bool     # the gold query returned no rows
    ordered: bool        # row order was required
    exec_ms: float       # execution time of the prediction

def score_prediction(db_path, gold_sql, pred_sql, timeout_s=30.0, max_rows=100_000) -> Score
```

### When row order matters
Only when the GOLD query has `ORDER BY` at its outermost level. Not when `ORDER BY` appears only inside parentheses (subquery, CTE body, `OVER (...)`, aggregate), inside a string or quoted identifier (`'…'`, `"…"`, `` `…` ``, `[…]`; doubling escapes the first three), or inside a comment (`-- …`, `/* … */`). Case and whitespace (including newlines or comments between `ORDER` and `BY`) do not matter. An `ORDER BY` after UNION/INTERSECT/EXCEPT at the outer level counts. Identifiers such as `border by_x` or `order_by` do not. The prediction's own ORDER BY never changes the rule.

### Comparing two results
1. Different column counts → not equal, reason `"column_count"`, even if both have no rows.
2. Both empty with equal column counts → equal.
3. `ordered=False`: rows are compared as a multiset (duplicates count). `ordered=True`: rows are compared as a list.
4. Column names never matter. Column order does not matter: the results are equal if ONE permutation of the predicted columns, applied to every row, makes them match. (Rearranging each row separately is not allowed: gold `[(1,2),(3,4)]` against `[(2,1),(3,4)]` is not equal.)
5. Values:
   - NULL equals NULL, and nothing else (not `0`, `''`, `'NULL'`, or `False`-like values).
   - int and float are compared by value: `1` equals `1.0`.
   - whole-number floats below 2**53 are exact, so they are compared exactly, like integers. Every other float is rounded to 12 significant digits first, so `0.1+0.2` equals `0.3`; `0.333333` does not equal `1/3`. Integers are always compared exactly, however large. Infinities work.
   - text never equals a number (`'1'` ≠ `1`), and is case- and whitespace-sensitive.
   - bytes never equal text.
6. Reasons when equal: `"match"` if it works with the columns as given, `"match_permuted"` if a permutation was needed.
7. Reasons when not equal, first that applies:
   - `"column_count"`
   - `"row_order"`: only when `ordered=True`; would be equal under `ordered=False`
   - `"duplicates"`: under some single column permutation the SETS of rows are equal, but the number of copies differs
   - `"row_count"`: different number of rows
   - `"values"`: everything else
8. The result does not depend on which input is called gold, except for the names of the column counts: `compare(a,b).equal == compare(b,a).equal`.
9. Wide results are fast: 30 columns by 1,000 rows, or 8 columns that all hold the same set of values in different arrangements, finish in under 2 seconds. Inputs are not modified.

### Scoring a prediction
- If the gold query does not run (`status != "ok"`) or is truncated: raise `GoldQueryError`. A broken gold query must never be scored silently.
- If the prediction's status is not `"ok"`: `correct=False`, `reason` = that status.
- If the prediction is truncated: `correct=False`, reason `"row_count"`, whatever its columns.
- `ordered` and `gold_empty` describe the gold query, also when the prediction fails. A missing or damaged database raises, as in `execute`.
- Otherwise, use `compare_results` with `ordered = has_top_level_order_by(gold_sql)`.

## `querylift.schema`

```python
@dataclass(frozen=True)
class Column:
    name: str
    type: str                              # as declared, "" if none

@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    table: str                             # the referenced table
    ref_columns: tuple[str, ...]

@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]           # in key order, () if none
    foreign_keys: tuple[ForeignKey, ...]   # in the order they were declared
    sql: str                               # the CREATE TABLE text stored in the database

def read_schema(db_path) -> tuple[Table, ...]
def example_rows(db_path, table: Table, n: int = 3) -> list[tuple]
def example_values(db_path, table: Table, n: int = 3) -> dict[str, list]
```

1. Everything is read from the database file. Tables come in the order they were created. Views and internal `sqlite_…` tables are left out.
2. A foreign key uses the spelling of the referenced table's own definition, even if the declaration used other upper or lower case. Without named target columns, it points to the primary key of the referenced table. A foreign key to a table or column that does not exist is left out. A composite key stays one `ForeignKey`.
3. `example_rows` returns the first `n` rows with the columns of `table.columns`. Generated columns are left out of both. "First" always means the order of the rows in the table, never the order of an index.
4. `example_values` maps every column that has a non-NULL value to its first `n` distinct non-NULL values. Columns keep the table's order; columns with only NULLs are left out.
5. Names with spaces, quotes, `%` or keywords work everywhere.
6. The file is never changed, and no file is created. A missing file raises `FileNotFoundError`. Text that is not valid UTF-8 is decoded with replacement characters, so results can always be encoded as UTF-8.

## `querylift.prompts`

```python
FORMATS = ("names", "names_fk", "ddl", "ddl_rows", "ddl_values", "ddl_inline", "qwen")
def schema_text(format: str, db_path) -> str
RULES: dict[str, str]    # name -> extra instructions; RULES["none"] is ""
def build_prompt(format: str, db_path, question: str, rules: str = "none") -> str
```

An unknown format raises `ValueError`. For this database (stadium has the rows `(1, 'Old Park')`, `(2, NULL)`; concert has the row `(1, 2020, 'O''Hare')`):

```sql
CREATE TABLE stadium (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE concert (stadium_id INT, year INT, "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year), FOREIGN KEY (stadium_id) REFERENCES stadium(id));
```

`names` (no text after the last line):
```
Table stadium, columns = [id, name]
Table concert, columns = [stadium_id, year, "Home Town"]
```
`names_fk` adds one line, only if there are foreign keys. A composite key gives one `a = b` per column pair:
```
Foreign_keys = [concert.stadium_id = stadium.id]
```
`ddl`: one blank line between tables. A single-column primary key is written on its column, a composite one on its own line. A column without a declared type has no type and no trailing space:
```
CREATE TABLE stadium (
  id INTEGER PRIMARY KEY,
  name TEXT
);

CREATE TABLE concert (
  stadium_id INT,
  year INT,
  "Home Town" VARCHAR(20),
  PRIMARY KEY (stadium_id, year),
  FOREIGN KEY (stadium_id) REFERENCES stadium(id)
);
```
`ddl_rows`: like `ddl`, with this directly after each table's `);` line (nothing for an empty table):
```
/*
Example rows:
id | name
1 | 'Old Park'
2 | NULL
*/
```
`ddl_values`: like `ddl`, with this instead (nothing if no column has values):
```
/*
Example values:
id: 1, 2
name: 'Old Park'
*/
```
`ddl_inline`: like `ddl`, with the values as a comment after the column definition and its comma. Columns without values have no comment:
```
CREATE TABLE stadium (
  id INTEGER PRIMARY KEY, -- 1, 2
  name TEXT -- 'Old Park'
);
```
`qwen` copies the evaluation code of the model's authors. For every table: its stored `CREATE TABLE` text and `;`, then `/*`, `3 example rows:`, `SELECT * FROM stadium LIMIT 3;`, the column names joined by four spaces, each row's values as `str(value)` joined by four spaces, `*/`, and an empty line.

Rules
1. A name is written in double quotes (inner double quotes doubled) exactly when SQLite could not use it as a table name or as a column name without them: `Home Town`, `order`, `if` (not possible as a table), or `current_date`, which would give today's date instead of the column.
2. Values: `NULL`; numbers as Python's `repr`; text in single quotes with inner single quotes doubled, every run of whitespace turned into one space, and text longer than 40 characters cut to its first 40 characters plus `...` inside the quotes (cut before doubling quotes); blobs as `<blob>`. The prompt is only read by the model, never run, so a `*/` inside a value gets no special treatment. These rules do not apply to `qwen`.
3. `build_prompt` returns, for every format except `qwen`:
   `{schema_text}` + `\n\nWrite one SQLite query that answers this question:\n` + the stripped question.
   For `qwen`: `{schema_text}` + `-- Using valid SQLite, answer the following questions for the tables provided above.\nQuestion: {question}\n\nPlease output only the final SQL query, starts with keyword `SELECT`.`
   With `rules` other than `"none"`, the text `RULES[rules]` and a blank line come between the blank line after the schema and `Write one SQLite query`. `qwen` takes no rules: `ValueError`.
4. Prompts depend only on the format, the database, the question and the rules, and are the same on every call.

## `querylift.answers`

```python
def sql_end(text: str) -> int | None
def extract_sql(text: str) -> str | None
def is_finished(text: str) -> bool
```

1. `sql_end` gives the position where the first statement ends: the first `;` outside quotes (`'…'`, `"…"`, `` `…` ``, `[…]`) and comments (`-- …`, `/* … */`), or the first code fence (three backticks), whichever comes first. The fence ends the statement even inside an unclosed quote. `None` means the statement may go on; a `;` inside a still unclosed quote does not end it.
2. `extract_sql` gets the whole answer of the model, including the part that we began for it. If the text begins with `SELECT` in any case (leading whitespace aside), the SQL starts there, and a later fence ends it. Otherwise, if it has a code fence, the SQL starts after the first fence and its language name (`sql`, `SQLite`, none, …). `SELECT` or `WITH` directly after the fence is SQL, not a language name. Otherwise it starts at the first word `SELECT` or `WITH` in any case, or at the beginning if there is none. It stops at `sql_end`, or at the end of the text. The result is stripped. It never ends with the `;` that ends the statement; only a `;` inside a quote or comment that is never closed can be last. An empty result is `None`.
3. `is_finished` gets what the model has written so far and says whether the first statement is complete: `sql_end` finds an end after the start described in rule 2. An opening fence alone does not finish an answer.
4. None of these functions ever raises for a `str`.

## `querylift.errors`

```python
CATEGORIES: dict[str, str]    # category -> meaning
def categorise(db_path, gold_sql: str, pred_sql: str | None, score: dict) -> str | None
```

`score` is a row of `scores.jsonl`. A correct prediction gives `None`, any other the first category that fits.
1. SQLite refused the query. A column can belong to the tables in the `FROM` clause of its own `SELECT` and of the `SELECT`s around it. These tables are in reach. A subquery inside `FROM` or `WITH` does not see the tables next to it.
   - `"invented join key"`: a column `a.x` that does not exist, another table in reach has `x`, and it is compared with a column of the same name, as in `ON a.x = b.x`. No other alias can repair this.
   - `"wrong alias"`: the same without such a comparison.
   - `"table not joined"`: only tables that are not in reach have the column.
   - `"invented name"`: a table that does not exist, or a column that no table has.
   - `"other invalid"`: every other error, and predictions without SQL.
2. The query ran, but the result is wrong.
   - `"output columns"`: right once columns are left out on one side.
   - `"duplicates"` and `"row order"`: as in the evaluator.
   - `"wrong tables"`: other tables than in the gold query. Names defined by `WITH` are not tables.
   - `"wrong values"`: the same tables, and each query has a text value that the other one lacks.
   - `"wrong logic"`: everything else, also timeouts.

## `querylift.stats`

```python
@dataclass(frozen=True)
class Interval:
    estimate: float   # percent or percentage points
    low: float
    high: float

def accuracy(scores: list[dict], seed: int = 0, n: int = 10_000) -> Interval
def difference(a: list[dict], b: list[dict], seed: int = 0, n: int = 10_000) -> Interval
def share_of_wins(runs: dict[str, list[dict]], seed: int = 0, n: int = 10_000) -> dict[str, float]
def kappa(pairs: list[tuple[str, str]]) -> float
```

Scores are rows of `scores.jsonl` with at least `id`, `db_id` and `correct`.
1. `accuracy`: `estimate` is 100 · correct / examples. `low` and `high` come from a bootstrap that draws whole databases with replacement (as many as there are) and recomputes the accuracy over all examples of the drawn databases. The same share of the sorted results is left out at each end: Φ(−t · √(k / (k − 1))) for k databases, where t is the 97.5% point of Student's t distribution with k − 1 degrees of freedom. That is 1.59% for 20 databases and approaches the usual 2.5% for many (expanded percentile interval, Hesterberg 2015).
2. `difference`: accuracy of `a` minus accuracy of `b`, with the same databases drawn for both. `a` and `b` must have exactly the same ids, in any order, each once, and the same `db_id` per id; otherwise `ValueError`. So must an empty list.
3. The same input and seed give the same result, whatever the order of the rows. `difference(a, b)` is the exact mirror image of `difference(b, a)`; `difference(a, a)` is all zeros. `low <= high`, and with one single database both equal the estimate.
4. `share_of_wins` draws whole databases as above, the same ones for all runs, and gives the percentage of draws in which each run has the most correct answers. A tie counts in equal parts, so the values add up to 100. All runs must have the same ids and databases; otherwise, and for no runs or empty runs, `ValueError`.
5. `kappa` is Cohen's kappa for two readers who labelled the same items: (observed agreement − agreement expected by chance) / (1 − agreement expected by chance). It is 1.0 if both always use the same single label.

## `querylift.batching`

```python
def make_batches(lengths: list[int], max_tokens: int = ..., max_size: int = ...) -> list[list[int]]
def answer_split(generator, run_dir, split, make_prompt, config, sample=None, batch_size=...) -> None
```

1. `make_batches` returns groups of positions in `lengths`. Every position is in exactly one group. In every group with more than one prompt, longest prompt · group size is at most `max_tokens`. No group is larger than `max_size` or empty. A prompt longer than `max_tokens` gets its own group. Groups are filled as far as these limits allow, with the longest prompts first. The same input gives the same groups.
2. `answer_split` asks `generator.generate(prompts)` once per batch and writes `config.json` and `predictions.jsonl` (one row per example, in the order of `load_split(split, sample)`) to `run_dir`. `config.json` contains `generator.settings()`, which must hold everything that can change an answer, also `answer_start`. `make_prompt(db_id, question)` never gets the gold SQL.
3. It can be interrupted at any moment, even in the middle of writing a line. The next call with the same arguments keeps finished batches, repeats an unfinished batch as a whole, and ends with the same file as a run without interruption. If the run is already complete, it changes nothing.
4. If `run_dir` was made with other settings or other prompts, it raises `ValueError` and changes nothing.

`load_split(name, sample=n)` returns `n` different random examples of the split, the same ones every time.

## `querylift.retrieval`

```python
def words(text: str) -> list[str]
class BM25:
    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75)
    def scores(self, query: str) -> numpy.ndarray      # one score per document
def ranking(scores) -> list[int]
def fuse(rankings: list[list[int]], k: int = 60) -> list[int]
def mask_question(question: str, tables: tuple[Table, ...]) -> str
def skeleton(sql: str) -> str
def hide_names(sql: str) -> str
def similarity(a: str, b: str) -> float
def used_tables(sql: str) -> set[str]
def table_text(db_id: str, table: Table, values: dict[str, list] | None = None) -> str
class ExamplePool:
    examples: list[Example]
    def __init__(self, examples: list[Example], families: list[list[str]])
    def allowed(self, db_id: str) -> list[int]
    def pick(self, order: Iterable[int], db_id: str, n: int) -> list[int]
    def random_order(self, db_id: str, question: str) -> list[int]
def load_pool() -> ExamplePool
```

1. `words` gives lower-case words. Names are split at underscores, at other punctuation and at camelCase borders (`petAge` and `pet_age` give `pet`, `age`). Numbers are words. A plural `s` is removed from words of 4 or more letters, except after another `s`, so `singers` and `singer` agree and `class` stays.
2. `BM25.scores`: Σ over the query's words (a repeated word counts again) of idf · tf · (k1 + 1) / (tf + k1 · (1 − b + b · length / mean length)), with idf = ln(1 + (N − df + 0.5) / (df + 0.5)), over `words` of the documents. Unknown words add 0. No documents, or only empty ones, do not raise.
3. `ranking` gives positions from the highest to the lowest score. Equal scores keep their order.
4. `fuse`: reciprocal rank fusion. A position's score is Σ 1 / (k + rank) over the rankings that contain it, with ranks from 1. Equal scores: the smaller position first.
5. `mask_question` replaces what belongs to one database by `_`: words that occur in the names of its tables or columns (compared with `words`, so singular and plural agree), quoted text, numbers, and capitalised words that do not begin a sentence. English function words and words that say what is asked (`of`, `the`, `is`, `total`, `number`, `list`, …; `name` is NOT one) are never masked for matching a name. Neighbouring masks become one; a comma between them keeps them apart. Other words and punctuation stay, separated by single spaces. It never raises.
6. `skeleton` gives the structure of a query: table and column names become `_`, constants `?`, aliases disappear, upper and lower case do not matter. Two queries that differ only in names, constants or aliases have the same skeleton. Text in double quotes is a constant. `*`, functions, operators, `DISTINCT`, `ASC`/`DESC` and the number of joined tables stay visible; an explicit `ASC` equals no direction. SQL that cannot be parsed gives its own text in lower case with single spaces.
7. `similarity` of two skeletons is the Jaccard index of their tokens counted with repetition: 1.0 for equal multisets, 0.0 for nothing in common. Symmetric.
8. `used_tables` gives the lower-case names of the database tables in a query, without names defined by `WITH`. Unparsable SQL gives an empty set.
9. `table_text` is `{database}: {table} ({column}, {column}, …)`. Underscores become spaces, and a trailing number of the database id is left out (`flight_1` gives `flight`). With `values` (as from `example_values`) follows ` {column}: {value}, {value}; {column}: …`, each value cut to 30 characters and this part to 900.
10. `ExamplePool` never offers an example of the question's own database or of a database in the same family (`allowed`). `related` names the relatives of databases that are in no family (the dev databases, from `manifest_dev.json`). `pick` walks through `order` and returns the first `n` allowed positions with different SQL (compared without case, spacing and a final `;`), because most Spider queries have two questions. `random_order` is a random order of all positions that depends only on the database and the question.
    `hide_names` replaces the tables of a query by `table1`, `table2`, … and its columns by `column1`, …, in the order they are first met; the same name (in any case) always gets the same replacement. Aliases, constants (also a text in double quotes without a table), `*` and the structure stay: the skeleton does not change. Unparsable SQL is returned as it is.
11. `load_pool` uses `train` only, with the families of `data/splits/manifest.json`.

## `querylift.prompts`, examples

```python
def build_rag_prompt(format: str, db_path, question: str, examples: list[tuple[str, ...]], place: str = "before", tables: set[str] | None = None) -> str
```
12. `examples` are (question, SQL) or (question, SQL, schema text), best first. They are shown in reverse order, so that the best one is closest to the question. `qwen` raises `ValueError`. Without examples and without `tables`, the result equals `build_prompt(format, db_path, question)`.
13. The block of examples is `Example questions about other databases, with their SQL:`, then per example an empty line, `Question: …` and `SQL: …` (each on one line, runs of whitespace as one space). A schema text stands unchanged before its `Question:`, separated by an empty line. With `place="before"` it stands before the schema, with `"after"` between the schema and the task. Blocks are separated by one empty line. Any other place raises `ValueError`.
14. `build_turns(format, db_path, question, examples)` gives a chat: per example (question, SQL, schema text), the best one last, a `user` message that has the form of the step 2 prompt with that schema, and an `assistant` message with the SQL on one line; then a `user` message equal to `build_prompt(format, db_path, question)`.
15. `tables` (lower-case names) limits the schema to these tables. Foreign keys to a table that is not shown are left out. `None` shows all.

## `querylift.correct`

```python
def is_empty(result: ExecResult) -> bool
def needs_retry(trigger: str, result: ExecResult) -> bool       # "invalid" | "empty" | "all"
def feedback(kind: str, db_path, sql: str | None, result: ExecResult) -> str   # "blind" | "error" | "hint"
def choose_attempt(results: Sequence[ExecResult]) -> int
def repair_aliases(sql: str, columns: dict[str, set[str]]) -> str | None
def run_once(db_path, sql: str | None, results: dict[str | None, ExecResult]) -> ExecResult
def repair(db_path, sql: str | None, results=None) -> str | None
def first_that_finds(db_path, candidates: Sequence[str | None], results=None) -> tuple[int, int]
def vote(db_path, candidates: Sequence[str | None], found_first: bool = False, results=None) -> tuple[int, list[int]]
def decided(groups: Sequence[int], left: int, leading: ExecResult) -> bool
```

1. Nothing here takes a gold query, a gold result or an example id. All SQL runs through `execute` with a limit of `TIMEOUT_S`.
2. `is_empty`: the query ran and gave no rows, or only NULLs. A result of 0 is not empty.
3. `needs_retry`: `invalid` asks again if the query did not run (any status but `ok`), `empty` also if it found nothing, `all` always. Any other trigger raises `ValueError`.
4. `feedback`: `blind` says only that the query is wrong. `error` passes on SQLite's message. `hint` adds what the schema says about a missing name: which tables have the column (compared without case) or that none has it, which table its alias stands for and that table's columns, or for a missing table the list of tables. A timeout, an empty result, and a result with rows (its number of rows, column names and first 3 rows, values cut to 40 characters) each have their own text for `error` and `hint`. Any other kind raises `ValueError`.
5. `choose_attempt`: the last attempt that found something, else the first that ran, else the last.
6. `repair_aliases` changes `T2.name` to `T1.name` if the table of `T2` lacks the column and exactly one other table of the same FROM clause has it. A side of `a.x = b.x` is never changed. None if nothing changed or the SQL cannot be parsed. `repair` applies it only to a query that SQLite rejects, and keeps the result only if it runs.
7. `vote`: queries with equal results form a group, by the rules of the evaluator (columns in any order; row order only if both queries have a top-level ORDER BY). Queries that do not run, run out of time or are cut off do not vote. The largest group wins, on a tie the one that began first; the answer is its first query. The second value is the sizes of the groups, largest first. If nothing runs: `(0, [])`. With `found_first`, groups whose result `is_empty` are left out (also from the sizes), unless all are.
8. `first_that_finds`: the position of the first candidate that runs and is not `is_empty`, else of the first that runs, else 0. The second value is how many candidates had to be asked for: up to and including the one that found something, else all.
9. `run_once` gives the result that `results` has for this query, or runs the query and adds its result. `repair`, `first_that_finds` and `vote` run every query through it. Several calls about the same database can share one `results`, so that no query runs twice. This changes no return value.
10. `decided`: whether `left` more answers can no longer change the result of `vote` with `found_first`. `groups` are the sizes it returned, `leading` is the result of its winner. True only if the leading result is not empty and its group is ahead of the second one by more than `left`. While nothing was found, one more answer that finds something wins, so a lead of empty results decides nothing.

## `querylift.assistant` and `app/server.py`
1. `Assistant.ask` yields events in this order: one `context`, one `attempt` per answer of the model, `examples` before the first prompt that uses them, one `answer`. For the same answers of the model it returns the same query as the final test: `careful=False` like `first_that_finds`, `careful=True` like `vote` with `found_first` over all 9 voters, but it stops as soon as the vote is `decided`.
2. Whoever stops listening in the middle of an answer blocks nobody. The lock on the GPU is held during one call of a model and never while the caller has the control.
3. No query runs twice for one question.
4. `as_table` fits into JSON for every result: blobs, broken text, integers above 2^53, infinite numbers. At most 200 rows, and at most the first 1,000 characters of a value, followed by a note about its full length.
5. The server answers only if it is called by the names `127.0.0.1` or `localhost`, so that another website cannot reach it through a name of its own. SQL from the page runs with the limit of 5 seconds and at most 10,000 rows.
6. Connections that are broken off do not stop the server from listening. With the usual event loop of Windows, two of them at a moment when the server is busy are enough, so `SERVER` names another one.
7. The page shows the result of the newest question or query. What arrives for an older one is ignored. While a query runs, no older result and no older verdict stays on the page, and none comes back if the query fails. How many answers agree, and how often such answers were right, is only shown for the query of the model. The shares are those in `analysis/step7/agreement.json`; if the system chose the database itself, the page says that they were measured with the right one.

## `querylift.training`

```python
IGNORED = -100
def clean_sql(sql: str) -> str
def encode_example(tokenizer, prompt: str, sql: str, answer_start: str = "SELECT") -> tuple[list[int], list[int]]
def visit_order(n_examples: int, n_visits: int, seed: int) -> list[int]
def learning_rate(step: int, n_steps: int, highest: float, warmup: float = 0.03) -> float
def subset(ids: Sequence[str], size: int, seed: int = 0) -> list[str]
```

1. `clean_sql` gives the query on one line with single spaces, without a final semicolon, and a first word `select` in any case becomes `SELECT`. Text in quotes ('…', "…", `…`) stays exactly as it is. For every train query, the result of the query on its database does not change.
2. `encode_example`: the tokens are those of the chat prompt plus `answer_start`, then those of the rest of the SQL, then the end-of-turn token. So the part before the answer is token for token what `Generator.texts` gives the model. Labels have the same length; they are `IGNORED` for the prompt and `answer_start`, and equal to the tokens for the rest, the end token included. SQL that does not begin with `answer_start` raises `ValueError`.
3. `visit_order` has length `n_visits`. Every block of `n_examples` positions contains each example once, in an order that changes from block to block. The same arguments give the same list.
4. `learning_rate` rises linearly to `highest` during the first `warmup` share of the steps (at least one step), then falls along a cosine towards 0. It is never negative and never above `highest`.
5. `subset` does not depend on the order of `ids`. For the same seed, a smaller subset is contained in every larger one.

## `querylift.data`: the lock on the final test
1. `load_split("dev")` raises `FinalTestLocked` unless `final_plan.json`, `manifest_dev.json` and `dev.jsonl` all exist in `SPLITS`, and the plan is still the one whose SHA-256 is in the manifest. Only `scripts/open_dev.py` writes `dev.jsonl`, and it refuses without the plan.
2. `load_split("test")` always raises `FinalTestLocked`.

## The public website in `docs/`
`scripts/build_site.py` writes `docs/data/`, `docs/db/` and `docs/style.css`, or the same files into another folder with `--out`. The other files are written by hand.
1. Every question of the final test is there once. The verdicts are those of `scores.jsonl` of the final system and of the original model, and the queries shown are the saved ones. No number comes from anywhere else. The builder runs these queries again and stops if one ends differently than in the saved run. `tests/test_site.py` builds everything again and compares every file.
2. The page needs no server: every file that it asks for is in `docs/`. All addresses are relative, because GitHub Pages serves it from a subfolder.
3. Questions, queries, notes and results are inserted as text, never as HTML.
4. Databases that are too large for a web page have the results of all shown queries saved instead.
5. The tables of a question are named exactly like the tables of its database, so that the page finds their columns. The search writes names in lower case.
6. The page shows the result of the newest query. It stops an older one that still runs, also one that still waits for its database, and an endless one after 5 seconds. Two statements in one query are refused, as in Python. If a file cannot be loaded, the page says so and loads it again for the next query.
7. Every result that is typed in `docs/index.html` is checked by `scripts/build_site.py`. A decimal or a percentage that no run gives is an error. Other whole numbers, such as the size of the video memory, are not checked.
8. `tests/test_browser.py` opens this page and the page of the demo in a real browser. For every question it compares what the page says with the saved runs: verdicts, notes, attempts, tables and result. It also checks the filters, the chart and the compare buttons.

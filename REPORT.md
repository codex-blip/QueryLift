# QueryLift report

How much do RAG, self-correction and fine-tuning each improve a small open text-to-SQL model? This file records decisions, rejected options, results, review findings and failures, step by step.

**Status:** all 7 steps are done. On the final test (Spider dev, 1,034 questions that nothing was tuned on) the original model answers 65.6% correctly and the final system 79.2%, +13.6 points [8.9, 17.9]. Fine-tuning alone brings +9.8. Without fine-tuning, a rule that repairs table aliases and asking again when nothing is found bring +8.2 together. The rule alone brings +2.8 and asking again alone +7.5, because they repair many of the same failures. Retrieved examples in the prompt do not make a single answer more accurate. The numbers of steps 2 to 5 come from our validation set `val`.

## Step 1: data, splits, executor, evaluator

### Data
- **Source:** the official Google Drive zip linked from the [Spider project page](https://yale-lily.github.io/spider), 206 MB, SHA-256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`. The download script refuses any other file.
- **Licence:** CC BY-SA 4.0, stated on the project page and on [Hugging Face](https://huggingface.co/datasets/xlangai/spider). Anything we publish that contains Spider data needs attribution and the same licence.
- **Rejected:** the Hugging Face copy. Its viewer shows questions and SQL, and we found no databases there. Execution accuracy needs the databases.

Every distinct training gold query was run through our executor (`scripts/check_gold.py`):

| | train_spider | train_others |
|---|---|---|
| Examples | 7,000 | 1,659 |
| Databases | 140 | 6 |
| Distinct gold queries | 3,981 | 750 |
| … that fail | 2 | 0 |
| … that return no rows | 132 (3.3%) | 568 (75.7%) |
| … with more than one correct answer | at least 269 (6.8%) | 0 found |

- **Broken gold SQL:** 3 examples use the 2 failing queries. They are dropped.
- **`train_others` is kept apart.** Three quarters of its gold queries return nothing, so execution cannot tell whether an answer is right. It is not used for validation. Step 5 can test whether it helps training.
- **Ambiguous gold:** a query such as `ORDER BY built_year DESC LIMIT 1` with two ships from the same year has two correct answers, and the gold holds only one. A correct model can lose these points. We find such queries by breaking ties in both directions and by running each query on copies of its database with the rows in another order (`ambiguity.py`). We flag them and also report accuracy without them.

### Validation split
| Split | Examples | Databases | easy / medium / hard / extra (%) | Empty gold | Ambiguous gold |
|---|---|---|---|---|---|
| train | 5,971 | 120 | 24.4 / 39.5 / 21.2 / 14.9 | 224 | 391 |
| val | 1,026 | 20 | 23.4 / 40.7 / 18.7 / 17.2 | 30 | 71 |

- **Options:** (a) pick databases at random; (b) keep related databases on the same side, and pick the most representative of many random draws.
- **Choice: (b).** Spider contains near-copies. For example, `chinook_1` and `store_1` are the same music shop with renamed tables, and eight databases share one `Student` table. Under (a), a copy of a validation database could be in training. Only RAG and fine-tuning use training data, so only they would gain.
- **Two databases are related if** they have a table with the same name and similar columns, or a nearly identical table of 5 or more columns under another name, or two columns holding largely the same rare text. Names are compared without case, underscores or plural endings.
- **Limits:** a family of more than 4 databases always goes to training, and no family may exceed 10% of validation.
- **Selection:** of 20,000 seeded draws, 98 met the limits and had 950 to 1,050 examples. We kept the one closest to the full data in difficulty and schema size. No model output was involved.

What to keep in mind when reading validation scores:
- **Excluded topics:** the family limit keeps 30 databases (1,718 of 6,997 examples, 24.6%) out of validation, mostly customer-and-order, student and "people" schemas.
- **Noise:** 1,026 examples would give a 95% interval of ±3.1 points at 50% accuracy if they were independent. They are not: there are only 568 distinct queries, which widens it to ±4.2 if questions with the same SQL always agree, and results within a database are related too. We will compare methods with a paired bootstrap that resamples whole databases, and will not choose between methods on a gap of a point or two.
- **Remaining overlap:** 8 generic questions, such as "how many students are there", occur on both sides for different databases. 78.5% of validation queries have a structure (names and values masked) that also occurs in training. That is normal for Spider, but it helps retrieval, so step 3 should report seen and unseen structures separately.

### SQL executor
- **Options:** (a) a separate process per query, killed after a timeout; (b) SQLite in our own process with its built-in limits.
- **Choice: (b).** Starting Python takes about 200 ms on this machine, against about 3 ms for a query in our own process, and later steps run many thousands of queries.
- **Safety layers:** a keyword check, an authorizer that allows only reading, `query_only`, and a file opened read-only. The lower layers are also tested on their own.
- **Limits:** 30 s, 100,000 rows, and 100 MB of text per query.
- **Known gaps:** the clock is checked between SQLite steps. Neither one very long function call nor the preparation of a query can be stopped early (the reviewer's worst prepared query took 16 s), and such a call could in theory hang a run. Large sorts use temporary files on disk.
- **Known quirk:** SQLite treats an unknown `"double-quoted"` name as a string. Turning this off would break gold queries: 1,494 of 7,000 `train_spider` examples contain double quotes. Some wrong column names will therefore run instead of failing, so the invalid SQL rate misses them.

### Evaluator
- **Options:** (a) the [official script](https://github.com/taoyds/test-suite-sql-eval); (b) our own comparison, checked against the official one; (c) test-suite accuracy, which runs each query on many generated databases.
- **Choice: (b).** (c) is stricter, but needs another large download. It remains an option for step 6.

| Situation | Official default | Ours |
|---|---|---|
| `DISTINCT` | removed from both queries | kept, because duplicates change the answer |
| Row order matters | if `order by` appears anywhere in the gold | if the gold's outermost query has it |
| Both results empty, different column counts | correct | wrong |
| Float noise, such as `0.1+0.2` against `0.3` | different | equal (12 significant digits) |
| Broken operators such as `> =` | repaired | invalid SQL |
| Column order | ignored | ignored |

`tests/test_official.py` runs both evaluators on an example of each row.

**Our numbers are not directly comparable with published ones**, mainly because of `DISTINCT`. For a comparison in step 6, we will also run the official script on the saved predictions.

**One database cannot prove that a query is right.** In the cross-check below, deleting the whole `WHERE` clause still gave the correct result in 105 of 1,674 cases (6.3%). Execution accuracy is therefore slightly generous. Step 6 finds at least 47 such answers among the 678 right ones of the original model, and 23 among the 819 of the final system. Most of this difference comes from one database.

### Checks
- **Unit tests:** 1,094 pass and 2 are skipped (file names that Windows does not allow). Two subagents wrote most of the executor and evaluator tests from `tests/SPEC.md` without reading the code.
- **Cross-check with the official code** (commit `e97acc5`): 24,290 pairs of gold query and made-up prediction on 138 databases. With `DISTINCT` kept on both sides, the only disagreements were 26 pairs where both results are empty and have different column counts, which is intended. The official default accepts 389 pairs that we reject, and rejects 25 that we accept. 62 pairs were skipped as too slow or too wide.
- **Difficulty labels:** identical to the official code on all 8,659 training examples.
- **Repeatable:** the gold check, the splits and the cross-check give the same output on every run.
- **End to end on validation:**

| Answer given to every question | Accuracy | Accuracy where the gold is not empty |
|---|---|---|
| The gold SQL | 100% (1,026/1,026) | 100% |
| `SELECT 1` | 1.66% (17/1,026) | 1.71% |
| A query that returns no rows | 0.78% (8/1,026) | 0% |

The last two rows show how many points are free.

### Review findings
Two fresh subagents reviewed the finished step, one for the code and one for data and claims. The fixes were tested, but not reviewed a second time.

| Finding | What we did |
|---|---|
| **Leak:** `store_1` (11% of the first validation split) was a copy of `chinook_1` in training | new rule for related databases, new split, regression test |
| Validation was concentrated: one database held 16.5% | limit of 10% per family |
| A short query could use gigabytes of memory | limit on the total size of a result |
| The ambiguity check missed ties in subqueries and undefined `GROUP BY` columns | broader check: 269 queries instead of 255 |
| The cross-check could have excused real evaluator bugs, although none had occurred | only the one expected difference is allowed; the others have their own tests |
| The cross-check depended on measured time, so its count changed between runs | fixed selection rule |
| One malformed prediction would have stopped a whole evaluation | format checked before scoring |
| The split's fingerprint in each summary was copied, not computed | computed, and a changed file is refused |
| Execution latency left out timeouts | included, with the number of values |
| This report said the Qwen paper does not mention Spider, and misdescribed two smaller facts | corrected |

The reviewer also compared our column matching with a brute-force check on about 107,000 random tables and found no difference.

### What failed along the way
- **First ambiguity check was wrong.** It used SQLite's `reverse_unordered_selects`, which ignores queries with `ORDER BY`, and found 1 query.
- **Column matching could take exponential time** when several columns held few distinct values. A test with 12 columns and 100 rows took 10.8 s. Colour refinement fixed it.
- **The first official cross-check hung** on one pair, because the official code tries up to nⁿ column orders.
- **Executor bugs found by the independent tests:** harmless write statements were labelled as empty queries, blocked `load_extension` calls as ordinary errors, timeouts could be 2.3 s late, and different invalid bytes could decode to the same text. No test managed to change a database.

### Model choice
**`Qwen/Qwen2.5-Coder-1.5B-Instruct`**: 1.54B parameters, Apache-2.0, 32,768-token context, instruction-tuned.

| Rejected | Why |
|---|---|
| Qwen2.5-Coder-3B-Instruct | stronger on code benchmarks, but under the `qwen-research` licence |
| DeepSeek-Coder-1.3B-Instruct | weaker on HumanEval (65.9 against 70.7 in the [Qwen report](https://arxiv.org/abs/2409.12186)) |
| StarCoder2-3B | not instruction-tuned |
| Granite-3B-Code-Instruct-2k | its model card says not to use it for new projects |
| Stable-Code-Instruct-3B | its community licence puts conditions on commercial use; Apache-2.0 has none |

**Caveat: the model may already know Spider.** The [Qwen2.5-Coder report](https://arxiv.org/abs/2409.12186) describes training on synthetic text-to-SQL data and uses Spider as a benchmark. It names datasets that were removed from training (HumanEval, MBPP, GSM8K, MATH), and Spider is not among them. Absolute scores may therefore be too high, and the gains from RAG or fine-tuning may look different from those of a model that has never seen Spider.

## Step 2: baseline

**Words used in this step**
- **Alias:** a short name for a table inside a query, such as `T1` in `FROM club AS T1`.
- **61.5 [56.4, 66.4]:** a result with its 95% interval, the range in which the true value probably lies. We compute it with a **bootstrap**: draw whole databases at random with replacement, compute the result again, repeat this 10,000 times, and see how much it varies.
- **Control:** an extra run that changes only one thing, to test an explanation.
- **Repetition penalty:** a setting that makes words less likely if they have already occurred.
- **16-bit weights:** each number of the model takes 16 bits. Rounding is then coarse enough to change an answer now and then.
- **Codebook:** the written rules for giving each failure one cause. **Cohen's kappa** says how well two readers agree beyond chance (0 is chance, 1 is perfect).

### Running on the laptop instead of Colab
All GPU work runs on the user's own RTX 4050 Laptop GPU (6 GB). Before fixing the model, `scripts/check_gpu.py` tested both things we need:

| Test | Memory | Speed |
|---|---|---|
| Generation in 16-bit, 16 questions at a time | 2.88 GB of weights, 5.15 GB peak | 0.51 s per question |
| QLoRA training, rank 16, one example at a time, including the longest one (1,667 tokens) | 1.07 GB of weights, 4.69 GB peak | 0.63 s per example |

Both fit, so the model choice is final. Two problems had to be solved first:
- **Windows slowed our script down 7 times.** It treats a program without a window as background work and saves power. One generation step took 187 ms, and 27 ms after switching this off for our process (`system.py`).
- **The library tried to download and run extra code** from the model hub. `USE_HUB_KERNELS=NO` prevents it.

### Decisions
| Question | Choice | Rejected |
|---|---|---|
| How to compare prompts | Change one thing at a time: 7 schema formats, everything else equal | Comparing complete published prompts: we could not tell which part helped. One of them, the prompt of the model's own authors, is included as a reference |
| How to run the model | Hugging Face transformers with the original 16-bit weights, the same library that step 5 needs for training | LM Studio: needs converted weights and another program. Step 5 trains in 4-bit, but will answer with the same 16-bit weights plus the trained adapter, so that only the training differs |
| How to pick words | Greedy decoding: always the most likely token, so the same prompt in the same batch gives the same answer | Sampling: adds noise to every comparison. Step 4 will need it |
| How to group errors | Automatic rules for all failures, and reading every failure for its root cause | Rules alone: they see that a query differs from the gold, not why it is wrong |

**Rule for choosing the format, written down before any run on `val`:** the highest validation accuracy wins, unless a format with a shorter prompt is within 1 point of it. Then the shorter one wins, because it is faster and leaves room for the retrieved examples of step 3.

### How should the answer start?
A chat model may first explain, or wrap its SQL in a code block. We can also begin the answer ourselves, so that the model has to continue it. Tested on 600 random *train* questions with the `ddl` format (no training has happened yet, so train questions are as good as any for this, and `val` stays unused):

| Start of the answer | Accuracy (95% interval) | Invalid SQL | Mean length |
|---|---|---|---|
| `SELECT` | **61.5** [56.4, 66.4] | 15.2% | 30 tokens |
| nothing | 59.8 [54.7, 64.8] | 16.8% | 37 tokens |
| a code block for SQL | 59.7 [54.2, 64.9] | 16.0% | 34 tokens |

- **Choice: `SELECT`.** It is the shortest, never adds text around the SQL, and is not less accurate than the others. Its limit: the answer cannot begin with `WITH`.
- **The gain of 1.7 points over nothing [0.2, 3.1] is half noise.** The model begins 559 of the 600 answers with `SELECT` by itself, so there both runs have to continue the same text. Still, 5 of the 10 questions gained are among these 559, because the same prompt is rounded differently in a batch of another shape (`analysis/step2/start_noise.py`). Without this noise the gain is 0.8 points [−0.2, 1.9]. With `ddl_inline`, the format that we chose later, it is 0.2 [−0.3, 0.8].
- **Explaining first did not help.** Without a start, the model began the other 41 answers with an explanation, and 17 of them were right. With `SELECT`, 22 of the same 41 were right.
- **The first version of this test was wrong.** Our rule for stopping the model treated an *opening* code fence as the end of the SQL, which cut off all answers with an explanation. We noticed 13 empty answers in a first run on 200 questions, fixed the rule and repeated the test.

### Do extra instructions help?
Reading failures on train questions showed four kinds of mistakes: columns written with the wrong alias (`T2.name` when `name` belongs to `T1`), joins that are not needed, extra columns, and text values in the wrong upper or lower case. We turned them into instructions and tested them on the same 600 train questions (`RULES` in `prompts.py`):

| Instruction added to the prompt | Accuracy | Difference (95% interval) | Invalid SQL | Queries with a `JOIN` |
|---|---|---|---|---|
| none | **61.5** | | 15.2% | 257 |
| `neutral`: three sentences about an office, a control | 61.2 | −0.3 [−2.4, 1.6] | 18.3% | 273 |
| `no_alias`: write names in full, no aliases such as T1 | 57.0 | −4.5 [−7.6, −1.5] | 24.2% | 277 |
| `full_names`: the same wish without a "not" | 56.7 | −4.8 [−7.4, −2.4] | 23.7% | 309 |
| `careful`: join only the tables you need, return only the columns asked for, copy text values exactly | 55.2 | −6.3 [−9.3, −3.3] | 23.7% | 352 |
| `all`: `no_alias` and `careful` together | 52.0 | −9.5 [−13.1, −5.9] | 28.5% | 353 |

- **Choice: no extra instructions.** Each one made the model worse, although each answered a real mistake. We repeated only `careful` with `ddl_inline`, the format that we chose later. It costs 4.8 points there [2.1, 7.6].
- **Any extra text disturbs the model a little, the content of `careful` much more.** `neutral` is as long as `careful`. It does not measurably change accuracy, but raises invalid SQL by 3.2 points [1.7, 4.8]. `careful` scores 6.0 points less than `neutral` [2.4, 9.4]. We tested only one neutral text.
- **Instructions can do the opposite of what they say.** Told to "join only the tables you need", the model joins in 352 queries instead of 257. Told not to use aliases such as T1, it still uses them in 264 of 277 queries with a join, and wrong aliases rise from 37 to 88.
- **We do not know why.** Every change led to more joins and more wrong aliases, also the neutral text and the repetition penalty below, which adds no words at all (352 joins).

### Which schema format?
The same small database in the seven formats. Most of them change one thing in an earlier format. Two change several things at once: `ddl` (the form, the column types and the keys, which a control below takes apart) and `qwen`.

```
names        Table author, columns = [id, name]
             Table book, columns = [id, title, author_id]
names_fk     … and: Foreign_keys = [book.author_id = author.id]
ddl          CREATE TABLE book (
               id INT PRIMARY KEY,
               title TEXT,
               author_id INT,
               FOREIGN KEY (author_id) REFERENCES author(id)
             );
ddl_rows     ddl, and the first 3 rows of each table:           1 | 'Frankenstein' | 1
ddl_values   ddl, and the first 3 different values per column:  title: 'Frankenstein', 'Around the Moon'
ddl_inline   the same values as a comment behind each column:   title TEXT, -- 'Frankenstein', 'Around the Moon'
qwen         the prompt of the model's own authors: the stored CREATE TABLE text, 3 rows, their own wording
```

Results on all 1,026 `val` questions (`scripts/compare.py`):

| Format | Accuracy (95% interval) | Difference to `ddl` | Invalid SQL | Prompt tokens, median | easy / medium / hard / extra |
|---|---|---|---|---|---|
| `names` | 47.2 [37.6, 57.7] | −15.7 [−24.5, −8.8] | 32.9% | 154 | 64 / 46 / 38 / 39 |
| `names_fk` | 46.9 [36.9, 57.3] | −16.0 [−24.4, −10.0] | 30.6% | 190 | 58 / 49 / 37 / 38 |
| `ddl` | 62.9 [53.9, 72.6] | | 15.5% | 260 | 80 / 67 / 50 / 43 |
| `ddl_rows` | 65.5 [57.1, 74.8] | +2.6 [−0.4, 5.9] | 15.2% | 751 | 85 / 68 / 58 / 41 |
| `ddl_values` | 66.3 [58.5, 74.9] | +3.4 [0.4, 6.5] | 15.1% | 728 | 85 / 70 / 56 / 43 |
| **`ddl_inline`** | 65.6 [56.9, 74.8] | +2.7 [0.2, 5.7] | 15.3% | 648 | 86 / 70 / 53 / 42 |
| `qwen` | 66.6 [58.0, 75.3] | +3.7 [−0.5, 7.8] | 14.8% | 830 | 86 / 67 / 61 / 44 |

- **Choice: `ddl_inline`, by a hair.** `qwen` has the most right answers (683). `ddl_inline` has 673, which is 0.97 points less, and the shortest prompt of the four leading formats, so the rule above picks it. With one right answer fewer it would have picked `ddl_values`. Repeating the runs with other batches could be enough for that (see the next section).
- **The four formats that show example data cannot be told apart.** `qwen` − `ddl_inline` is +1.0 [−2.5, 5.0]. So the expected cost of a wrong choice is about 1 point, but up to 5 are possible. "Our format is better than the authors' prompt" would be an unsupported claim. `qwen` also ran with our `SELECT` start, which its authors do not use.
- **The form matters more than the information.** As a control we wrote exactly the names of `names` as `CREATE TABLE` text without types and keys (`analysis/step2/bare_ddl.py`). It scores 61.1, which is 13.9 points more than `names` [8.2, 21.5]. Types and keys add only 1.8 points to that [−1.4, 4.6]. Our explanation, not tested: the model has read much more `CREATE TABLE` text than lists of names in brackets.
- **One database exaggerates this.** In `student_1` the table of students is called `list`. With `names` the model mostly asks for a table `students` that does not exist, and 7 of 68 answers are right. With bare `CREATE TABLE` text 41 are. Without this database the gain is still 11.4 points [7.3, 15.5].
- **Example data helps to write text values.** Failures in which each query has a text value that the other lacks fall from 18 with `ddl` to 1 or 2. The share of invalid SQL hardly changes.
- The scores without empty and without ambiguous gold results rank the formats in the same order, apart from two ties.

### Checks on the setup
| Question | Test | Result |
|---|---|---|
| Does the model know the databases by heart? | all `val` questions without any schema | 5.6% right. Of these 57 answers, about 45 use only names that are in the question, and most of the others only common words such as `year` or `country`. This does not rule out that it has seen Spider together with its schemas |
| What would the model's default repetition penalty do? | 1.1 instead of 1.0 (the defaults would also pick words at random, which we did not test), 600 train questions, `ddl` | **−7.7 points** [−10.7, −4.7]. The penalty makes every word of the prompt less likely, and SQL must repeat names from the schema: invented names rise from 6 to 21, wrong aliases from 37 to 67 |
| Does it matter which questions share a batch? | batches of 8 instead of 32, same questions | 40 of 600 queries change, accuracy by 0.2 points [−0.7, 1.1]. So differences below about one point can come from batching alone |
| Can a run be repeated exactly? | three train runs repeated with the final code | all 1,800 answers identical, byte for byte |

### Latency
50 random `val` questions, answered one at a time, with the formats taking turns (`scripts/latency.py`, saved in `runs/latency_val`).

**These times are from a slowed-down laptop.** It was plugged in, but the driver reported that it limits the graphics card because of heat. One generation step took about 75 ms in a later check, no matter whether it served 1 or 16 questions. In our first GPU test a step took 27 ms. So the demo can probably be faster, and later steps must measure the baseline again next to the new method.

| | `names` | `names_fk` | `ddl` | `ddl_rows` | `ddl_values` | `ddl_inline` | `qwen` |
|---|---|---|---|---|---|---|---|
| Median time per question | 2.6 s | 2.7 s | 2.2 s | 1.9 s | 1.9 s | **2.1 s** | 1.8 s |
| 95% are faster than | 5.1 s | 5.3 s | 4.7 s | 5.7 s | 5.3 s | **5.1 s** | 4.6 s |
| Tokens written, median | 38 | 39 | 30 | 24 | 24 | 28 | 24 |

- **For typical prompts, writing costs time and reading hardly does.** The formula *42 ms + 0.31 ms per prompt token + 65.5 ms per written token* explains 99% of the variation among the 350 measurements. Writing one token takes as long as reading about 200. Only very long prompts matter: 7,000 tokens take about 2 s to read.
- **Time does not speak for `ddl_inline`.** A shorter prompt saves almost nothing, and in this sample its answers took slightly longer than those of `qwen` (0.25 s on average [0.03, 0.49]) and `ddl_values` (0.15 s [0.02, 0.30]). The other reasons for our rule remain: room for the examples of step 3, and memory for training in step 5.
- **Running the SQL takes 0.2 ms in the median.** Five of the 1,026 queries need more than 3 s, and one of these was stopped at the limit of 30 s.

### What goes wrong?
Fixed rules (`errors.py`) sort every failure by how it differs from the gold query:

| Failures on `val` | `names` | `names_fk` | `ddl` | `ddl_rows` | `ddl_values` | `ddl_inline` | `qwen` |
|---|---|---|---|---|---|---|---|
| invalid: wrong alias, another table at the same place has the column | 149 | 159 | 55 | 51 | 48 | 67 | 38 |
| invalid: joined with `a.x = b.x`, but only one of the two has `x` | 28 | 20 | 14 | 7 | 7 | 10 | 6 |
| invalid: the column's table is not joined at this place | 73 | 56 | 68 | 79 | 80 | 73 | 93 |
| invalid: a name that the database does not have | 77 | 73 | 13 | 10 | 11 | 3 | 8 |
| invalid: other | 11 | 6 | 9 | 9 | 9 | 4 | 7 |
| right rows, but extra or missing columns | 7 | 10 | 11 | 9 | 9 | 9 | 10 |
| right rows, but repeated too often or not often enough | 11 | 11 | 22 | 28 | 29 | 25 | 25 |
| right rows in the wrong order | 1 | 1 | 2 | 1 | 2 | 2 | 1 |
| wrong rows, other tables than the gold query | 110 | 120 | 86 | 82 | 86 | 88 | 78 |
| wrong rows, same tables, each query has a text value that the other lacks | 8 | 14 | 18 | 1 | 1 | 1 | 2 |
| wrong rows, same tables, any other difference | 67 | 75 | 83 | 77 | 64 | 71 | 75 |
| **all failures** | 542 | 545 | 381 | 354 | 346 | 353 | 343 |

- **`CREATE TABLE` text reduces wrong names.** The form alone (the control above) lowers invented names from 77 to 9 and wrong aliases from 149 to 78. With types and keys, wrong aliases fall further to 55. Of the 77 invented names, 52 are in `student_1`.
- **Right tables go together with right answers.** When `ddl_inline` uses the same tables as the gold query, 81% of its answers are right (627 of 772). Otherwise 18% are (46 of 254). Still, 145 of the 353 failures use the right tables.
- These rules see symptoms. For the reasons we read the failures.

### Why does it go wrong? All 353 failures of `ddl_inline`, read one by one
**Method.** Five subagents shared the failures. For each one they looked at the question, the schema, both queries and both results, ran their own queries when unsure, and chose one cause from a codebook (`analysis/step2/codebook.md`). The labels with a short note each are in `analysis/step2/labels.jsonl`.

**Reliability.** A sixth reader labelled 50 random failures again without seeing the first labels. Both chose the same of 16 causes in 44 cases (88%, Cohen's kappa 0.87, before any correction). Four of the six disagreements had one reason, a missing cause for guessed codes, which we then added. The author of the codebook labelled 20 others before seeing any label, and 19 agreed. The reviewer of this report read 25 more and disagreed with one. But all readers, and the author, are the same AI model (Claude). So this shows that the rules are clear, not that every label is true.

| Cause | Failures | Share | Example |
|---|---|---|---|
| **Wrong tables or columns** | **168** | **48%** | |
| reads a column from a table that does not have it | 57 | 16% | `fastestLapSpeed` from `qualifying`, it is in `results` |
| uses an existing column or table that means something else | 36 | 10% | `MAX(Duration)` for "the oldest actor" |
| joins a table that is not needed | 35 | 10% | districts, joined with the districts that have a store |
| guesses a code instead of looking it up | 22 | 6% | `team_id = 'BS1'` instead of the team's name in `team` |
| leaves out a needed table | 16 | 5% | counts swimmers without the table `record` |
| joins the right tables on the wrong columns | 2 | 1% | |
| **Wrong logic** | **85** | **24%** | |
| grouping, counting, sums | 39 | 11% | "total revenue of companies started by founder" without `GROUP BY` |
| "not", "never", "both", "or" | 24 | 7% | "both 2005 and 2007" as `year IN (2005, 2007)` |
| filters | 17 | 5% | "users that have logged in" without a filter on `user_login` |
| sorting and `LIMIT` | 5 | 1% | |
| **Right column, wrong alias** | **34** | **10%** | `SELECT T2.name FROM races AS T1 …` |
| **Right rows, wrong output**, or a misspelled value | **26** | **7%** | the same teacher once per student |
| **Not the model's mistake** | **40** | **11%** | |
| more than one answer is right | 23 | 7% | "the most sections", and four documents are tied |
| the answer is right, the gold query is wrong | 17 | 5% | "the fewest captains", but the gold query sorts for the most |

- **The model copies example values.** In 32 answers it compares a column with one of this column's example values, although neither the question nor the gold query contains it (`analysis/step2/copied_values.py`). Asked about the team "Boston Red Stockings", it writes `team_id = 'BS1'`, the first value shown for this column. 31 of the 32 are wrong. In formats without example values this happens in at most 1 answer. But copying mostly replaces another mistake: `ddl` answers only 4 of the same 32 questions correctly, so copying costs at most 0.4 points against `ddl`.
- **The model is unsure about aliases.** A wrong alias is the main cause of 34 failures and involved in at least 67. In 46 answers whose first column has a wrong alias, the model gave the number it wrote (the 2 in `T2.name`) a median probability of 0.50 (middle half 0.48 to 0.53), and the best other number 0.41. In 180 right answers it was 0.56 (0.50 to 0.67) against 0.36. So its confidence tells us only a little (`analysis/step2/alias_confidence.py`, run `val_ddl_inline`).
- **Answers that begin with `T2` are risky.** The first alias is wrong in 35 of 105 of them (33%), but in only 11 of 264 that begin with `T1` (4%). Our explanation, not tested: in `SELECT T2.name FROM club AS T1 JOIN member AS T2` the model has to write the 2 before it has written which table `T2` is.
- **Which failures could a program notice without the gold query?** 157 end with an error message, 1 runs into the time limit, and 44 return nothing, `NULL` or 0. The other 151 look like normal answers. An empty result is only a hint: 33 of 77 such answers are right.
- **What would correct names be worth?** The readers repaired all 157 invalid queries by hand, with the smallest change that makes the names valid (`analysis/step2/repairs.jsonl`, scored by `score_repairs.py`). 85 are then right, which would add 8.3 points. 34 of them needed only other column names or aliases (3.3 points), 50 also another table, and 1 another change. Where several repairs were equally small, the reader picked one. A model that reads the error message may do worse, because it does not know the gold query, or better, because it may rewrite everything: all 157 are worth 15.3 points.
- **The simple alternative:** a rule that corrects only the aliases fixes 22 answers (2.1 points) without calling the model (`alias_check.py`). Self-correction in step 4 has to beat these 2.1 points.
- **Spider's own queries are often wrong.** For at least 82 of the 1,026 questions (8%) the gold query does not answer the question properly, 29 of them in `baseball_1`. We only looked at the 353 failures, so there may be more. In 65 of the 82 the model made a mistake as well. We keep all questions, because removing some after seeing the results would mean choosing our own test. But 100% is out of reach for any model here.
- **The failures are not independent.** Most questions exist in two wordings, so the 353 failures come from 226 different gold queries.

### How sure are we?
- **`val` has only 20 databases.** An accuracy is known to about ±9 points. Differences are known better, to about ±2 to ±4 points between similar formats, because both runs answer the same questions and the difficulty of a database cancels out.
- **Our intervals are corrected for this small number.** In a simulation with our 20 databases (`analysis/step2/coverage.py`), plain bootstrap intervals contained the true value in only 86 to 92% of the cases. We leave out 1.6% of the draws at each end instead of 2.5% ([expanded percentile interval, Hesterberg 2015](https://arxiv.org/abs/1411.5279)), which gives 89 to 95%. So even now a "95% interval" promises a little too much.
- **Choosing on `val` makes the chosen score look better.** The best of seven noisy scores is partly the luckiest one. Our rule picked the third best, which makes this effect smaller, not zero. The unbiased number comes from Spider dev in step 6.
- **The start of the answer and the extra instructions were tested with `ddl` and repeated only in part with `ddl_inline`.**
- **The model may have seen Spider during its training** (see the caveat in step 1).

### Review findings
Fresh subagents reviewed the code and this report. The code reviewer repeated all scores, prompts and counts from the saved files. Neither found a data leak or a bug that changes an accuracy. The fixes were tested, but not reviewed a second time.

| Finding | What we did |
|---|---|
| The choice of `ddl_inline` hangs on one question. In the reviewer's simulation of repeated runs, the rule picks `ddl_values` in 47%, `ddl_inline` in 46% and `qwen` in 7% | the four formats are called a tie. The choice stays, because the rule was fixed before the runs |
| Plain bootstrap intervals are too narrow with 20 databases | corrected intervals, everything computed again |
| Half of the gain from beginning with `SELECT` is noise | real effect computed separately |
| The repairs also added joins, and "at most" was wrong | split by kind of change, claim corrected |
| "Wrong alias" and "wrong values" counted other mistakes too | stricter rules, a new category, more tests |
| "The model reacts to the words, not to their meaning" contradicts our own runs | removed. We now say that we do not know why |
| "Example values hurt" was not shown, and the count had no definition | definition, script, and a comparison with `ddl` on the same questions |
| The claims about aliases went too far | weaker wording, and all numbers printed |
| One label was wrong, and two gold queries were not marked as faulty | corrected |
| The latency script did not save its settings and could overwrite its result | own folder with settings, refuses to overwrite |

The reviewer would also label 05296 and 05297 as `extra_join`. We kept `column_not_there`: the model used the table only because it expected the column there.

### What failed along the way
Described above: the first, unfair test of the answer's start, four attempts at better instructions, and Windows slowing down our script. Also:
- **An interruption could leave half a line in a saved run.** The independent tests found it. Now an interrupted run ends with the same file as an uninterrupted one.
- **Our instructions to the readers were wrong in one point.** They said that the order of columns matters, which our evaluator ignores. Two readers noticed, and no label changed.

## Step 3: retrieval (RAG)

**Words used in this step**
- **Example:** a train question with its gold SQL, shown to the model in the prompt.
- **BM25:** keyword search. **Embedding:** a vector for the meaning of a text; similar texts have similar vectors. **Hybrid:** both rankings merged. **Re-ranker:** a slower model that reads the question and one candidate together and sorts the best 30 again.
- **Masked:** table names, column names and values are hidden before searching, so that questions are compared by what they ask and not by their topic.
- **Structure:** the SQL without names and constants, such as `select _ from _ where _ > ?`.
- **Random control:** random examples in place of similar ones. It separates "examples help" from "similar examples help".

### Result in short
- **We see no sign that solved examples help this model.** On `val`, no examples score 65.6%, random examples 65.1%, and similar examples 60.3 to 62.5%, depending on the search.
- **Better search found better examples, but the answers did not improve.** The model often copies table names and structures from the examples.
- **Showing only the 5 best tables of the database is the only kind of retrieval that looked useful:** +0.9 points on `val` [−0.5, 2.6] and +1.2 on train [−0.3, 2.8]. Neither is certain. Invalid SQL falls from 15.3% to 11.9% on `val`, but only from 17.2% to 16.3% on train.
- **When nobody names the database,** the search finds the right one of 140 for 82.8% of the `val` questions (71.0% on train), and accuracy falls from 65.6% to 52.2% (train: 63.3% to 44.3%).

### Decisions
| Question | Choice | Rejected |
|---|---|---|
| Where may examples come from? | `train` only, never from the question's own database or from a related one (the families of step 1) | All of `train`: for the train questions that we tune on, the same question in other words would be shown with its answer |
| How to compare search methods | First how often a found example has the structure of the gold query, then SQL accuracy | Accuracy alone: it cannot tell a bad search from a model that ignores good examples |
| How to search | Keyword, embedding (`bge-base-en-v1.5`) and hybrid (reciprocal rank fusion), each with plain and masked questions, each with and without a re-ranker (`bge-reranker-base`), and `draft` (examples whose structure resembles the model's own first SQL) | A vector database: comparing with all 5,971 examples is fast enough (0.6 ms by keywords, 6.5 ms by embeddings with the time for the question's own vector) |
| How to rank databases | By their single best table | Adding up several tables, or one text per database: both found fewer databases on train |

Masking questions and showing examples as question and SQL without a schema come from [DAIL-SQL](https://arxiv.org/pdf/2308.15363). The merging formula with k = 60 comes from [Cormack et al. (2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).

**Rule written down before the answer runs:** on the 600 train questions of step 2, the highest accuracy wins, unless a cheaper method is within 1 point. `val` then confirms the choice against random examples.

### Does the search find good examples?
Share of `val` questions for which one of the best examples has the same structure as the gold query. At most 83.4% are possible, because the others have no such example in the allowed databases.

| Search | Best 1 | Best 3 | Best 5 | Best 3 after re-ranking |
|---|---|---|---|---|
| random | 0.7 | 1.9 | 3.2 | |
| keyword, plain | 16.1 | 27.0 | 33.0 | 23.7 |
| embedding, plain | 12.3 | 21.8 | 26.7 | 18.4 |
| hybrid, plain | 15.2 | 26.5 | 31.0 | 20.1 |
| keyword, masked | 21.6 | 34.5 | 40.3 | 33.1 |
| **embedding, masked** | **25.0** | 37.9 | **43.9** | 32.4 |
| hybrid, masked | 24.1 | **38.1** | 43.8 | 32.9 |
| draft (needs a first answer) | 51.4 | 52.5 | 52.9 | |

- **Masking helps every method**, by 7 to 16 points among the best 3.
- **Hybrid search is no better than embeddings alone here.**
- **The re-ranker finds fewer matching examples.** Probably because it was trained to judge whether a text answers a question, while we need questions that are asked alike. We did not test this reason. It also adds about 18 ms per question.
- **`draft` looks better than it is.** It finds a match for 73.0% of the questions whose first answer was already right, but only for 13.6% of the others, which need help.
- On the 600 train questions the order is nearly the same.

### Do the examples help the model?
All on the 600 train questions. The reference is the step 2 prompt without examples: 63.3% [58.9, 67.9], 17.2% invalid.

| 5 examples, before the schema | Accuracy | Difference to no examples | Invalid SQL |
|---|---|---|---|
| random | 62.8 | −0.5 [−3.6, 2.5] | 21.8% |
| embedding, masked, re-ranked | 62.2 | −1.2 [−4.8, 2.4] | 23.2% |
| hybrid, masked | 61.8 | −1.5 [−5.4, 2.3] | 24.2% |
| embedding, masked | 61.7 | −1.7 [−5.6, 2.1] | 25.5% |
| draft | 61.0 | −2.3 [−6.0, 1.4] | 25.0% |
| keyword, masked | 59.8 | −3.5 [−7.5, 0.4] | 26.3% |
| keyword, plain | 57.3 | −6.0 [−10.3, −2.0] | 30.7% |
| embedding, plain | 55.8 | −7.5 [−12.5, −2.8] | 32.0% |

Then we tried to repair it:

| Change | Masked embeddings | Draft | Random |
|---|---|---|---|
| 1 example | 62.2 | 62.3 | 63.0 |
| 3 examples | **63.2** | 61.8 | 62.8 |
| 5 examples | 61.7 | 61.0 | 62.8 |
| 5 examples, between schema and question | 58.7 | | 61.8 |
| 3 examples, neutral names in their SQL (`table1.column2`) | 62.0 | | |
| 3 examples, each with its own tables | 62.8 | | |
| 3 examples as finished turns of a chat, with their own tables | 62.3 | | 62.3 |

- **No variant beats the prompt without examples.** By our rule, step 3 uses no examples. With 20 runs against one baseline, even a small win would have been weak evidence.
- **Plain search is clearly worse than random examples** (embedding −7.0 [−11.9, −2.2], keyword −5.5 [−9.5, −1.6]).

**Confirmation on `val`** (1,026 questions, 3 examples):

| Examples | Accuracy | Difference to no examples | Without `student_1` | Invalid SQL |
|---|---|---|---|---|
| none | 65.6 [56.9, 74.8] | | | 15.3% |
| random | 65.1 [57.4, 73.9] | −0.5 [−5.2, 3.7] | +1.1 [−1.8, 4.4] | 17.8% |
| keyword, masked | 62.5 [52.8, 72.5] | −3.1 [−8.7, 1.3] | −1.1 [−4.1, 2.2] | 22.2% |
| hybrid, masked | 62.3 [53.5, 71.8] | −3.3 [−8.2, 1.4] | −1.8 [−5.4, 2.2] | 22.7% |
| embedding, masked | 61.6 [50.8, 72.9] | −4.0 [−11.1, 1.9] | −1.6 [−5.8, 3.0] | 22.3% |
| embedding, masked, re-ranked | 60.3 [49.9, 71.4] | −5.3 [−11.7, −0.1] | −3.0 [−6.6, 0.9] | 23.6% |

- **One database causes more than half of the loss** (26 of 41 answers with masked embeddings). In `student_1`, 45 of 68 answers were right without examples and 19 are with masked embeddings. So "similar examples hurt" is not certain. No run shows a gain either, but all runs share the same questions, and small gains stay possible: masked embeddings with 3 examples reach up to +1.9 points on `val` and +3.9 on train within their intervals.
- **Re-ranking makes no certain difference to the answers:** −1.3 points on `val` [−4.6, 1.5], +0.5 on train [−2.3, 3.4].
- We ran re-ranking after keyword and hybrid search only as a search measurement, not with the model, because it found fewer matching examples there too.

### Why do examples not help?
**The model copies names.** Invalid answers that use a name which the database does not have, and how many of these names stand in the shown examples (`analysis/step3/copied_names.py`, 600 train questions, 5 examples):

| Examples | Unknown names | Of these, in the examples |
|---|---|---|
| none | 8 | |
| random | 16 | 3 |
| embedding, masked | 41 | 21 |
| keyword, masked | 53 | 33 |
| keyword, plain | 85 | 72 |
| embedding, plain | 93 | 78 |

These counts are lower limits: they cover only invalid answers and only names in the SQL of the examples, not in their questions. By chance, at most 2 of the 8 unknown names of the baseline stand in the same examples. Plain search finds examples about the same topic, whose names look right and are wrong. That probably explains why it does worst.

**All 217 changed answers on `val`, read one by one** (none against 3 examples by masked embeddings; `analysis/step3/labels.jsonl`, rules in `codebook.md`):

| 129 became wrong | | 88 became right | |
|---|---|---|---|
| structure of an example copied where it does not fit | 43 | a needless join or column is gone | 31 |
| name copied from an example | 36 | operation learned from an example (`NOT IN`, `INTERSECT`, `GROUP BY`) | 21 |
| name invented from the words of the question | 15 | right names, not explained by an example | 20 |
| column from the wrong table | 16 | other | 6 |
| other logic | 9 | the old answer was acceptable too | 6 |
| the new answer is acceptable too | 7 | right only by luck | 4 |
| was right only by luck | 3 | | |

- **Copied name:** `student_1` has a table `teachers`. Two of the three examples use a table `teaches` from another database, and the model then writes `teaches`. 13 answers fail this way.
- **Copied structure:** "the organisation with the most outcomes" needs a join. All three examples use one table, so the model leaves the join out.
- **Learned:** for "which faculty members do not advise any student" it now writes `EXCEPT` instead of looking in the wrong table (a train question).
- **Copying names is not the whole reason.** With neutral names, the model no longer copies real names (18 become 0; 2 answers copy `table1`), and invalid SQL falls from 24.0% to 18.8%. But accuracy does not rise: −1.2 [−4.7, 2.1]. The benefit seems to disappear as well: 47 valid answers use the wrong tables, about as many as without examples (50), against 27 with real names. That is a guess from counts, not a test.
- **Similar examples with another structure do worse than random ones** (`analysis/step3/matching.py`). For 637 `val` questions, none of the 3 examples has the structure of the gold query. There, similar examples score 49.3%, random ones 56.5% and none 56.0%. Similar minus random is −7.2 [−11.5, −2.1], and −6.3 [−10.9, −1.1] without `student_1`. So the harm comes from examples that look alike but do not fit, and not from examples as such. For the 389 questions with a match, similar examples bring no clear gain: +0.5 [−3.0, 5.2] over none. (A match is known only from the gold query, so this is no usable rule.)
- **Different prompts fail on different questions.** 74.2% of the `val` questions are answered right with masked embeddings or without examples. Random examples do the same (73.9%), so similarity plays no role here. Always picking the right one is impossible, but this gives step 4 something to vote on.
- **Limits of the reading.** Each answer had one reader, all three are the same AI model as the author, and reader A checked for luck and faulty gold queries first while reader B found none. So the last two rows on the left may be too small. The causes are what the readers saw as most likely. Nobody read the answers changed by random examples, so we do not know how many of these causes would appear there too. The reviewer checked 30 labels, agreed with 27, and we corrected two.

### Which tables does the question need?
**The database is given.** The search ranks the tables of the database (keyword and embedding search merged, over names and example values; chosen on train), and the prompt shows only the best ones. No examples.

| | Accuracy on train | Accuracy on `val` | Invalid SQL on `val` | Prompt tokens, `val` |
|---|---|---|---|---|
| all tables | 63.3 | 65.6 | 15.3% | 648 |
| best 5 | 64.5, +1.2 [−0.3, 2.8] | **66.5**, +0.9 [−0.5, 2.6] | 11.9%, −3.5 [−6.7, −0.6] | 543 |
| best 3 | 64.7, +1.3 [−1.4, 4.2] | 64.8, −0.8 [−3.9, 2.6] | 14.4%, −1.0 [−4.6, 2.3] | 358 |

What happens on `val` (`analysis/step3/tables_shown.py`):

| Tables shown | Group | Questions | Right with all tables | Right with the best ones |
|---|---|---|---|---|
| 5 | the database has no more than 5 | 567 | 429 | 432 (batch noise) |
| 5 | tables cut, all needed ones kept | 408 | 230 | **250** |
| 5 | tables cut, a needed one lost | 51 | 14 | 0 |
| 3 | tables cut, all needed ones kept | 541 | 346 | **375** |
| 3 | tables cut, a needed one lost | 118 | 47 | 10 |

- **A shorter schema helps, a lost table costs the answer.** With 5 tables the first effect is larger, with 3 the second.
- **Choice: the best 5 tables. This is not what our rule picked.** On train, 3 tables were ahead by one answer and cheaper, but `val` did not confirm them. So 5 was chosen after seeing `val`, and its +0.9 is slightly too optimistic. So is the result on both splits together: +1.0 [−0.1, 2.2], invalid SQL −2.5 [−4.5, −0.8]. Without the database `document_management`, the gain on `val` is only +0.4 [−0.8, 1.8]. We call it promising, not proven.
- 3 of the 9 answers gained come from questions with an unchanged schema, which is only batch noise.

**The database is not given.** 140 databases of train and `val` with 735 tables. Any other database than the right one counts as wrong.

| Search on `val` | Right database first | Among the best 3 | Right database and right answer |
|---|---|---|---|
| keyword | 52.4 | 83.1 | 34.0 |
| embedding | 77.4 | 92.9 | 47.1 |
| hybrid | 82.7 | 93.5 | 51.8 |
| **hybrid, with example values** (best on train) | **82.8** | 93.9 | **52.2** [44.7, 59.7] |
| the same, re-ranked | 72.2 | 89.3 | 44.6 |

- On the 600 train questions the chosen search finds the right database for 71.0% (44.3% right database and right answer). `val` is easier here.
- With the best 5 tables the last number of the chosen search is 52.4.
- **Here hybrid search does help**, by 4 to 5 points over embeddings. The re-ranker helps only the weak keyword search.
- **Some misses cannot be solved.** "How many employees do we have?" fits several databases, and "Which countries have more than one mountain?" fits both `climbing` and `mountain_photos`. Spider's questions were written for a known database.
- The databases that we search include the 20 of `val`. That is not a leak: their schemas are part of the input.

### Latency
50 `val` questions, one at a time, the three prompts taking turns (`analysis/step3/latency.py`):

| Prompt | Median | 95% are faster than | Prompt tokens, median |
|---|---|---|---|
| no examples | 0.90 s | 2.26 s | 650 |
| 3 examples | 0.87 s | 2.11 s | 799 |
| 3 examples as chat turns | 1.04 s | 2.21 s | 1,566 |

The laptop was not slowed down by heat as in step 2, so these times cannot be compared with the ones there. The difference between 0.90 and 0.87 s means nothing. Searching costs little: for one question at a time (`analysis/step3/search_latency.py`), the median is 0.6 ms by keywords, 6.5 ms by embeddings, 18.3 ms more with the re-ranker, and 5.4 ms to rank the tables of a database. `draft` needs a whole first answer. We did not time the prompt with 5 tables. It is shorter, so it should not be slower.

### Review findings
Fresh subagents reviewed the code and this report. The report reviewer recomputed nearly all numbers and found no wrong accuracy, but several explanations that claimed too much. The code reviewer rebuilt all prompts, rescored runs and checked every shown example. They found no leak and no bug that changes a result by more than 0.1 points. The corrections were not reviewed again.

| Finding | What we did |
|---|---|
| "A wrong example is harmful" ignored the control: random examples hardly ever match either and do no harm | compared with random examples on the same questions, claim corrected |
| "Copying stops completely" with neutral names was wrong. The script searched the original SQL instead of the SQL shown, and missed two copies of `table1` | script fixed |
| "Good and bad effects have the same source" left out that the baseline has just as many failures with wrong tables | number added, now called a guess |
| The fall in invalid SQL with 5 tables was quoted for `val` only | train and both together added, also the dependence on one database |
| "Does not help" and "well supported" were too strong, "the best search scores 61.6%" was misleading | intervals and range given |
| Search times were measured in batches, but compared with answers given one at a time | measured again, one at a time |
| Queries close to the time limit of 30 s can change their score when the computer is busy: one of 1,026 answers did in a second scoring | known limit, about 0.1 points per answer. The saved scores stay |
| The high match rate of `draft` comes from questions that were already right | stated |

### What failed along the way
- **The main idea of this step.** Examples were expected to help.
- **Six mistakes in our search code**, found by tests that an independent subagent wrote from the contract: names after `AS` stayed in the structure, `3.5` was split in two, and four smaller ones. We stopped the running job, deleted its half-finished run, computed all rankings again and started over.
- **The first version of the database ranking** added up the scores of several tables and preferred large databases.

## Step 4: self-correction and voting

**Words used in this step**
- **Self-correction:** the model sees its own failed query and what went wrong, and writes a new one.
- **Greedy:** always take the most likely next word. **Sampling:** pick words at random according to their probability, so that each answer can differ. The **temperature** says how much: 0.5 is careful, 1.0 is the model's own probability.
- **Voting** (also called self-consistency): get several answers, run them all, and take the *result* that most of them share.
- **Voter:** one answer in a vote.

### Result in short
- **Voting is the first method that clearly helps: 75.6% on `val`, +10.0 points [5.7, 14.3].** It needs 9 answers per question, or about 6 with an early stop. The plain vote, which was fixed before we saw any result on `val`, scores 75.1% (+9.6 [5.2, 13.9]). Every voter goes through a rule that repairs aliases. The rule alone brings 2.1 points.
- **Letting the model correct itself helps little: 68.9%, +3.3 [1.2, 5.4].** Two of these 3.3 points come from a simple rule that needs no model.
- **A cheap alternative:** ask again only when no answer so far finds anything. 73.3%, +7.7 [4.1, 11.3], with 1.66 answers per question. Asking again without the rule does as well: 73.7%, +8.1 [4.4, 11.7], with 1.84 answers. So the rule adds nothing to the accuracy of this method on `val`. It saves answers.

### Decisions
| Question | Choice | Rejected |
|---|---|---|
| What may the model learn about its failure? | SQLite's error message, facts from the schema, its own result | Anything about the gold query. No function in `correct.py` receives it |
| How to show the failed attempt | As a conversation | One new message with all attempts: 69.0% against 68.7% on train, no real difference |
| When to ask again | When SQLite rejects the query | Also for empty results (no gain), or for every answer (no gain, see below) |
| How to compare answers in a vote | By their results, with the rules of our evaluator | By their text: two different queries can both be right |
| Time limit for attempts | 5 s. The final answer is scored with the usual 30 s | 30 s: slow queries would block the vote |

**Rule written down before the runs:** the 600 train questions decide. The highest accuracy wins, unless a cheaper method is within 1 point. `val` confirms.

### Self-correction
600 train questions, up to 3 retries. The baseline has 63.3% and 17.2% invalid SQL.

| Method | Accuracy | Difference | Invalid SQL | More answers |
|---|---|---|---|---|
| retry, told only "this query is wrong" (control) | 63.7 | +0.3 | 16.5% | 301 |
| retry with SQLite's error message | 64.3 | +1.0 [0.2, 2.0] | 15.0% | 284 |
| retry with error message and a hint from the schema | 66.2 | +2.8 [1.6, 4.2] | 11.7% | 244 |
| **alias rule**, no model | 66.7 | +3.3 [2.0, 4.7] | 11.2% | 0 |
| **alias rule, then retry with hint** | **68.7** | +5.3 [3.6, 7.1] | 7.0% | 153 |
| the same, attempts in one new message | 69.0 | +5.7 [4.0, 7.4] | 7.3% | 155 |
| the same, new attempts with temperature 0.5 | 69.0 | +5.7 [4.0, 7.5] | 6.8% | 149 |
| the same, temperature 1.0 | 69.0 | +5.7 [4.0, 7.4] | 6.0% | 147 |
| the same, also for empty results | 68.7 | +5.3 [3.6, 7.1] | 6.8% | 279 |
| the same, and every answer is reviewed once | 68.7 | +5.3 [3.6, 7.2] | 7.2% | 600 |

- **The hint** says which tables have the missing column, and which columns the wrongly used table really has. The **alias rule** changes `T2.name` to `T1.name` if only the table of `T1` has a `name`, and only if the query then runs.
- **The error message alone helps little, because the model repeats itself.** After reading it, the model wrote exactly the same query again for 78 of 103 questions. With the hint it was 50 of 103.
- **Only the first retry matters.** With greedy answers, rounds 2 and 3 added no right answer on train (`analysis/step4/rounds.py`), and 0 or 1 on `val`. At temperature 1.0 they added 3 on train. So the method is one retry.
- **The model did not review its own work.** Shown the result of its query and asked whether it answers the question, it repeated 556 of 600 queries unchanged. No answer more was right than without the review. We tried only one wording, and it offers to "write the same query again".

### Several answers per question
Each voter is an answer that we already had or sampled. The first is always the baseline. The alias rule is applied to every voter.

| 600 train questions | Accuracy | Difference | Invalid SQL | Answers per question |
|---|---|---|---|---|
| vote: 5 prompts of step 3 (all tables, best 5, best 3, random examples, similar examples) | 72.5 | +9.2 [6.8, 11.5] | 4.3% | 5 |
| vote: one prompt, baseline and 4 samples at temperature 0.5 | 73.0 | +9.7 [7.3, 12.2] | 4.2% | 5 |
| vote: the same at temperature 1.0 | 71.8 | +8.5 [6.3, 10.9] | 3.8% | 5 |
| vote: all 9 (5 prompts and 4 samples) | 74.5 | +11.2 [8.5, 14.0] | 2.7% | 9 |
| **vote: all 9, empty results only if nothing else is found** | **75.8** | +12.5 [9.6, 15.5] | 2.7% | 9 |
| first of the 9 that finds something | 73.7 | +10.3 [7.6, 13.2] | 2.7% | 1.93 |

- **Different prompts or random samples?** On train both kinds of voters are equal (72.5 and 73.0 with 5 voters). On `val` the 5 prompts are better: 74.0 against 72.1, or 75.0 against 72.4 with empty results last, a difference of 2.6 [0.9, 4.7]. So the prompts of step 3, none of which helped alone, are good voters.
- **How much is the majority worth?** "The first answer that finds something" is the control: the same answers, no majority. The final vote beats it by 2.2 points on train [1.1, 3.4] and 2.3 on `val` [1.0, 3.9]. So of the +10.0 points on `val`, 2.3 come from the majority and 7.7 from the rule and asking again together. Alone, the rule brings 2.1 and asking again 8.1: they repair many of the same failures, so their gains do not add up.
- **Empty results mislead a vote.** Different wrong queries often agree on finding nothing. We noticed this while reading failures on `val`, and then tested the change on train, where it adds 1.3 points [0.2, 2.7]. On `val` it adds 0.5 [0.0, 1.2].
- **The choice depends on an idea that came from `val`.** With the plain vote, the first-that-finds method was only 0.8 points behind on train [−1.0, 2.6], and our rule would have picked it, because it is much cheaper. With "empty results last" the gap became 2.2 points, and the vote wins. We thought of this change after seeing failures on `val`, so the 75.6% are slightly too optimistic. We take all three methods to the final test in step 6.

### Confirmation on `val`
| Method | Accuracy | Difference | Invalid SQL | Answers per question |
|---|---|---|---|---|
| baseline | 65.6 [56.9, 74.8] | | 15.3% | 1 |
| retry, told only "wrong" (control) | 65.8 | +0.2 [0.0, 0.6] | 14.8% | 1.45 |
| retry with error message | 67.0 | +1.4 [0.3, 2.6] | 12.6% | 1.41 |
| retry with hint | 67.6 | +2.0 [0.8, 3.5] | 9.7% | 1.35 |
| alias rule | 67.7 | +2.1 [0.7, 3.8] | 10.0% | 1 |
| alias rule, then retry with hint | 68.9 [60.5, 77.2] | +3.3 [1.2, 5.4] | 6.8% | 1.24 |
| first that finds something | 73.3 [65.9, 80.8] | +7.7 [4.1, 11.3] | 1.2% | 1.66 |
| vote, 5 samples | 72.1 [64.0, 80.1] | +6.5 [3.2, 9.9] | 3.3% | 5 |
| vote, 5 samples, empty results last | 72.4 [64.5, 80.3] | +6.8 [3.4, 10.3] | 3.3% | 5 |
| vote, 5 prompts | 74.0 [66.6, 80.9] | +8.4 [4.1, 12.5] | 1.9% | 5 |
| vote, 5 prompts, empty results last | 75.0 [67.8, 81.9] | +9.5 [5.3, 13.4] | 1.9% | 5 |
| vote, all 9 | 75.1 [67.3, 82.5] | +9.6 [5.2, 13.9] | 1.2% | 9 |
| **vote, all 9, empty results last** | **75.6 [68.0, 82.9]** | +10.0 [5.7, 14.3] | 1.2% | 9 |

- The retries are counted with 3 rounds, as they were run.
- **9 voters or 5?** On `val`, the 5 prompts alone are only 0.6 points behind all 9 [−0.2, 1.5]. On train the gap is 1.7 [0.3, 3.1].
- **Preferring results that are not empty fits Spider very well.** Only 23 of the 600 train questions and 30 of the 1,026 `val` questions have an empty gold result. On these 30, the baseline has 18 right, the plain vote 21, and the vote with empty results last 15. In a real application, where "nothing found" is often the right answer, this preference could do harm. Without empty gold results the final vote scores 76.4%, without ambiguous ones 76.5%.
- **Time per question** was measured in step 5, see the table there: 0.97 s (median) for one answer, 9.4 s for all 9.
- **An early stop saves a third of the answers.** If we stop asking as soon as no later answer can change the result, 6.2 answers per question are enough on `val`, and every final answer stays the same (`analysis/step4/voters.py`). Our first version also stopped when empty results were in the lead, although one later answer that finds something still beats them. This changed 5 answers. The review of step 7 noticed it.
- **More voters keep helping, but less and less:** 67.7, 70.2, 72.1, 73.9, 75.0, 75.0, 75.3, 75.3, 75.6% with the first 1 to 9 voters.
- **Hard questions gain the most.** Accuracy with the plain vote rises from 52.6 to 66.7% for hard questions and from 42.0 to 60.2% for extra hard ones, against 85.8 to 88.8% for easy ones.
- No single database explains the gain: without `tracking_grants_for_research` it is still +9.0 [5.0, 13.1].

### Agreement works as a confidence signal
Accuracy on `val` by the size of the winning group in the plain vote (`analysis/step4/ceiling.py`):

| Voters that agree | 9 of 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| Questions | 441 | 144 | 110 | 78 | 82 | 51 | 44 | 35 | 29 |
| Right | 93% | 83% | 73% | 58% | 56% | 47% | 52% | 34% | 41% |

For 12 questions no answer runs. The demo of step 7 can show this agreement to the user.

### What still goes wrong
**The votes that failed although a voter was right.** At least one voter is right for 85.1% of the `val` questions, the plain vote for 75.1%. We read the 102 missed questions one by one (`analysis/step4/labels.jsonl`, rules in `codebook.md`):

| Reason | Questions |
|---|---|
| most voters misunderstand the question or logic in the same way | 34 |
| most voters use the same wrong table, column or value | 24 |
| the chosen answer is acceptable: faulty gold query, or several right answers | 18 |
| right rows, but extra or missing columns, or duplicates | 13 |
| the "right" voter was right only by luck | 6 |
| the right votes were divided among several results, or tied | 6 |
| other | 1 |

- **Voting cannot fix what the model does not know.** In 58 of 102 cases the voters share the same mistake. (Answers that crash have no vote, so the winning group is sometimes small.)
- 24 of the 102 are not real losses. So the real gap to a perfect choice is smaller than 85.1 − 75.1.
- Ties are rarer in the table than in reality, because an earlier reason in the list was chosen first.

**The 92 retries that stayed wrong:** 53 repeated the failed query, 15 failed for a new reason, 16 ran with a wrong meaning, 5 still lacked a table that the hint had named, and 3 are acceptable. When the model does react to a hint, it often replaces a table instead of joining the one it needs.

Each question had one reader (the last 7 were read by the author after the review), and all readers are the same AI model as the author.

**Which failures are left?** Of 250 failures of the final vote on `val`, 12 are invalid queries (157 of 353 without the vote). The rest runs and looks normal: 106 use wrong tables, 87 the right tables with wrong logic, and 42 have extra or missing columns, duplicates or the wrong order. This is what fine-tuning has to improve.

### All variants tried
Besides those in the tables, we ran on train: the error message in one new message (64.8), the alias rule with the blind retry (66.7) and with the error message (67.0), the best 5 tables with alias rule and hint (69.2), votes without the alias rule (70.5 to 71.3), a vote of 3 prompts (70.2), 5-voter votes with empty results last (74.0 and 74.2), and three other orders of first-that-finds (72.5 to 73.3). None beats the chosen one. With so many tries, the best one is partly luck.

### Review findings
A fresh subagent rebuilt the votes, rescored runs and read 25 labels. They found no leak and no wrong score, but two wrong conclusions. The corrections were not reviewed again.

| Finding | What we did |
|---|---|
| "Different prompts are not needed" holds on train only. On `val`, 5 prompts beat 5 samples | the missing runs added, claim withdrawn |
| "Empty results last" came from reading `val` and changed the choice of method | said openly, all three methods go to the final test |
| Preferring non-empty results fits Spider, where gold results are rarely empty | numbers for empty gold results and a warning added |
| The share of questions with a right voter was counted before the alias rule, the vote after it | script fixed (85.1%), 7 more questions read |
| No times, not all variants listed, some wording too strong | stated or corrected |

### What failed along the way
- **Our conclusions about voting changed three times.** First the different prompts of step 3 seemed special, then samples looked just as good on train, and on `val` the prompts were better again. And the control showed that most of the gain is the second chance, not the majority.
- **Independent tests found 5 mistakes in the alias rule and the hint** in rare queries, such as a subquery that uses the same alias again. We stopped the running job, fixed them and started again. No repaired answer changed.

## Step 5: fine-tuning (QLoRA)

**Words used in this step**
- **Fine-tuning:** continue the training of a finished model on our own examples: question and schema in, gold SQL out.
- **LoRA:** the 1.5 billion weights stay as they are. Next to every weight matrix `W` we train two thin matrices, and the model uses `W + (α/r)·B·A`. The **rank** `r` is their thickness: a higher rank can learn more, and memorise more.
- **QLoRA:** during training the frozen weights are stored in 4 bits instead of 16, so that everything fits in 6 GB.
- **Loss:** how surprised the model is by the gold SQL, token by token. **Loss masking:** only the tokens of the SQL count, not those of the prompt.
- **Overfitting:** the model memorises the training examples instead of learning something that also works on new databases.

### Result in short
- **Fine-tuning raises one single answer from 65.6 to 77.5% on `val`, +11.9 points [8.5, 15.7].** That is as good as 9 answers of the original model with a vote (75.6), at the cost of one.
- **Fine-tuning and several answers add up: 82.8% with "first answer that finds something"**, +17.3 [12.2, 22.4], 1.1% invalid SQL and 1.58 answers per question.
- **After fine-tuning, the majority vote is not needed.** All 9 voters reach 82.9%, a difference of 0.1 [−0.3, 0.5].
- **Similar examples in the prompt do harm** (−6.0 [−12.4, −1.3]). The model never saw such prompts in its training, so this says nothing about a model trained with them.

### Decisions
| Question | Choice | Rejected |
|---|---|---|
| What to train | QLoRA: 4-bit weights (NF4, double quantization), LoRA on all linear layers, α = 2r | Full fine-tuning: weights, gradients and optimizer do not fit in 6 GB |
| Training code | Our own loop, about 100 lines (`scripts/train_lora.py`) | The library TRL: less code, but it hides the loss masking that this project should explain |
| Prompt | Exactly the prompt of the baseline | A mix of prompts with examples or fewer tables. It might help the voters, but then we could not say what fine-tuning alone does |
| What counts in the loss | Only the SQL after `SELECT`, and the end sign | The whole text: the model would mostly learn to repeat schemas |
| Long examples | Limit of 3,300 tokens, so no example is left out | 2,048 tokens: would drop 423 examples (7%), all from large databases |
| Learning rate, dropout | 2·10⁻⁴ and 0.05, usual values; 3% warm-up, then a cosine down to 0 | Tuning them: about an hour per try, and more choices made on `val` |
| Data | `train` only, 5,971 examples | `train_others`: most of its gold queries find nothing |

**Rules written down before the results.** (1) The rank with the highest accuracy on `val` wins, unless a smaller rank is within 1 point. (2) That rank is trained on all data. Its last save point is used, unless an earlier one is more than 1 point better. Rank, save point and the method to combine with were all chosen on `val`, so the numbers below are probably slightly too optimistic.

### Which rank, and how much data?
Five short trainings. Each reads 2,400 examples, so all have the same number of steps.

| Rank | Different examples | Accuracy on `val` | Difference to baseline | Invalid SQL | Loss, training examples | Loss, `val` |
|---|---|---|---|---|---|---|
| (baseline) | 0 | 65.6 | | 15.3% | 0.50 | 0.460 |
| 4 | 2,400 | 70.8 | +5.2 [0.7, 9.8] | 11.8% | 0.133 | 0.180 |
| **16** | 2,400 | 73.3 | +7.7 [4.2, 11.3] | 10.8% | 0.105 | 0.188 |
| 64 | 2,400 | 70.3 | +4.7 [1.8, 7.8] | 14.2% | 0.082 | 0.208 |
| 16 | 1,200, read twice | 73.7 | +8.1 [4.0, 12.7] | 11.9% | 0.068 | 0.195 |
| 16 | 300, read 8 times | 68.8 | +3.2 [0.1, 6.6] | 15.2% | 0.001 | 0.426 |

- **Rank 16 wins.** It beats rank 4 by 2.5 points [0.5, 4.5] and rank 64 by 3.0 [−0.1, 6.5]. Each training ran once with one seed, so part of these gaps may be luck.
- **We cannot say why rank 16 is best.** The ranks differ in how much they can learn, but not only in that. With α = 2r the factor α/r is 2 for all of them, and a thicker matrix then changes the weights more: after the same training, the whole correction has a size of 4.8, 8.1 and 15.1 for ranks 4, 16 and 64 (Frobenius norm, `analysis/step5/lora_size.py`). A large correction is not bad in itself. That of the final model is 18.5.
- **300 examples are memorised.** The training loss falls to 0.001, while the loss on `val` first falls to 0.20 and then climbs back to 0.43. This is overfitting as in a textbook. Accuracy is still 3.2 points above the baseline.
- **1,200 or 2,400 different examples make no visible difference** (−0.4 [−2.7, 2.5] for 2,400) at this length of training.

### The long training
Rank 16, all 5,971 examples, each read twice. 3.7 hours of computing, with one break after 800 examples, from which it continued.

| Examples read | Accuracy on `val` | Difference to baseline | Invalid SQL | Loss, training examples | Loss, `val` |
|---|---|---|---|---|---|
| 2,984 | 69.5 | +3.9 [0.7, 7.6] | 12.3% | 0.100 | 0.199 |
| 5,968 (one pass) | 77.7 | +12.1 [8.1, 16.3] | 7.7% | 0.071 | 0.191 |
| 8,952 | 77.3 | +11.7 [8.7, 15.2] | 8.4% | 0.040 | 0.223 |
| **11,936 (two passes)** | **77.5** | +11.9 [8.5, 15.7] | 8.7% | 0.033 | 0.244 |

- **More data and longer training help:** +3.8 points [1.2, 6.6] over the best short training (`r16_1200`), +4.2 [1.9, 6.7] over `r16_2400`. We cannot say which of the two it is, because both grew together.
- **The second pass did not help.** Accuracy stays the same while the loss on `val` rises. The rule still chose the last point.
- **Loss and accuracy disagree.** The loss asks for the exact words of the gold query, accuracy only for the right result. Someone who stops training at the lowest loss on `val` would have stopped after 1,984 examples. The loss was measured on 100 questions only.
- **A save point in the middle is not a short training.** After 2,984 examples the long run has 69.5%, while the short training has 73.3% after 2,400. In the long run the learning rate was still high at that point; in the short one it had come down to 0.

### With and without steps 3 and 4
The same methods as before, with both models, on `val`. The retry asks at most 3 times, the voters are those of step 4.

| Method | Original model | Fine-tuned | Gain from the method, fine-tuned | Invalid SQL, fine-tuned | Answers per question, fine-tuned |
|---|---|---|---|---|---|
| one answer | 65.6 | 77.5 [69.7, 85.4] | | 8.7% | 1 |
| only the 5 best tables | 66.5 | 77.4 | −0.1 [−1.8, 1.5] | 6.9% | 1 |
| only the 3 best tables | 64.8 | 75.0 | −2.4 [−4.7, −0.2] | 10.0% | 1 |
| 3 random examples | 65.1 | 76.6 | −0.9 [−2.8, 1.6] | 10.8% | 1 |
| 3 similar examples | 61.6 | 71.4 | −6.0 [−12.4, −1.3] | 15.4% | 1 |
| alias rule, then retry with hint | 68.9 | 79.2 [71.1, 87.2] | +1.8 [0.5, 3.1] | 4.9% | 1.18 |
| **first that finds something** | 73.3 | **82.8 [76.1, 89.4]** | +5.4 [2.8, 7.6] | 1.1% | 1.58 |
| vote, 5 samples, empty results last | 72.4 | 79.7 | +2.2 [0.7, 3.9] | 5.6% | 5 |
| vote, 5 prompts, empty results last | 75.0 | 83.3 [77.1, 89.2] | +5.8 [2.9, 8.3] | 1.3% | 5 |
| vote, all 9 | 75.1 | 82.4 [75.5, 88.7] | +4.9 [2.3, 7.1] | 1.1% | 9 |
| vote, all 9, empty results last | 75.6 | 82.9 [76.2, 89.2] | +5.5 [2.7, 7.8] | 1.1% | 9 |
| database not given, one answer | 52.2 | 62.9 [55.8, 70.0] | | | 1 |

- **Fine-tuning helps every method** by 7 to 12 points. For the final vote it is +7.3 [4.9, 10.2].
- **The methods overlap.** Fine-tuning alone brings 11.9 points, several answers with the alias rule 7.7 to 10.0, both together 17.3 and not 20 to 22. They overlap on queries that do not run: 54 questions are fixed by both, and in 50 of them the baseline's query fails. Fine-tuning also fixes many queries that ran but were wrong (86 of its 169), several answers only few (10 of 83).
- **Different prompts are better voters than random samples:** 83.3 against 79.7, a difference of 3.6 [0.9, 6.3]. For the original model it was 2.6. Our guess, not tested: with fewer tables in the prompt, there are fewer wrong tables to take a column from.
- **"First that finds something" is now the method of choice**, because a cheaper method within 1 point wins. In step 4 the 600 train questions decided this and `val` confirmed. Now they belong to the training data, so `val` had to decide, and only the final test can confirm. The best score on `val` (83.3, five prompts) is within 1 point too.
- **Agreement still works as a confidence signal:** if all 9 voters agree (641 of 1,026 questions), 94% are right. If 5 or 6 agree, 53% are.

### Time per question
50 `val` questions, one at a time, both models in one session (`analysis/step5/latency.py`). Counted: tokenizing, generation, and for the methods with several answers also running and comparing the queries (about 10 ms at most). Not counted: the search for tables and examples. With 50 questions, "95% below" rests on the 2 or 3 slowest ones.

| Method | Original: median | mean | 95% below | Fine-tuned: median | mean | 95% below |
|---|---|---|---|---|---|---|
| one answer | 0.97 s | 1.08 s | 2.41 s | 0.83 s | 1.09 s | 2.74 s |
| only the 5 best tables | 0.89 s | 0.98 s | 1.98 s | 0.72 s | 0.96 s | 2.02 s |
| alias rule, then one retry | 0.97 s | 1.20 s | 3.22 s | 0.86 s | 1.26 s | 3.56 s |
| first that finds something | 0.97 s | 2.37 s | 13.99 s | 0.86 s | 2.21 s | 10.31 s |
| vote with early stop | 6.12 s | 6.59 s | 15.32 s | 4.73 s | 6.40 s | 17.03 s |
| vote, all 9 | 9.41 s | 9.61 s | 19.00 s | 7.63 s | 9.51 s | 23.04 s |

Fine-tuning costs no time, because the LoRA matrices are added into the weights once. "First that finds something" is as fast as one answer for most questions, and slow for the few that need many tries. The row "vote with early stop" was computed again in step 7 from the same measured times, because the vote had stopped too early (see step 4). The means were 6.39 and 6.26 s before.

### What did the model learn, and what not?
We read all 231 failures of the fine-tuned model one by one, with the rules of step 2 (`analysis/step5/labels.jsonl`, `fixed_causes.py`).

| Cause | Failures of the baseline | Fixed | Failures now | New (the baseline was right) |
|---|---|---|---|---|
| column used in a table that does not have it | 57 | 46% | 56 | 10 |
| wrong counting, grouping or averaging | 39 | 26% | 26 | 4 |
| wrong column or table | 36 | 56% | 23 | 7 |
| joined a table that is not needed | 35 | 94% | 7 | 3 |
| wrong alias | 34 | 65% | 7 | 5 |
| "both", "never", "all" and the like | 24 | 67% | 7 | 0 |
| reasonable answer to an ambiguous question | 23 | 43% | 10 | 2 |
| guessed a code instead of looking it up | 22 | 45% | 6 | 1 |
| extra or missing columns, repeats | 21 | 43% | 18 | 4 |
| wrong or missing filter | 17 | 47% | 8 | 3 |
| the gold query is wrong | 17 | 6% | 28 | 1 |
| left out a table | 16 | 12% | 13 | 2 |
| other causes | 12 | 17% | 22 | 5 |
| all | 353 | 48% | 231 | 47 |

- **It learned how Spider queries are built:** fewer needless joins, clean aliases, set operations. It copies example values from the schema in 5 answers instead of 32.
- **It learned less about what a question means:** counting the right thing, or noticing that another table is needed.
- **71 of the 231 remaining failures (31%) have a faulty gold query**, against 82 of 353 before. Their number hardly changes, because the model cannot learn to repeat an error in the data, so their share grows while other failures disappear.
- **It also learned bad habits.** It compares with the *word* `"null"` in 4 answers. The original model never did, but 18 gold queries in `train` do. It writes text in double quotes in 191 answers (5 before), as Spider does. SQLite then silently reads a misspelled column as text. And in 7 answers a column such as `name` belongs to two joined tables, and the query does not say which one; the baseline never failed like this.
- **Tested and rejected:** a reader suspected that the model unlearned `DISTINCT`. It begins 5.0% of its queries with it, before 5.5% (`analysis/step5/distinct.py`).
- Each failure had one reader, all of them the same AI model as the author. Two readings of the same questions, in steps 2 and 5, agree on faulty gold queries in 63 of the 74 cases that at least one of them marked.

### Review findings
A fresh subagent recounted every number, rescored the fine-tuned run with its own comparison, rebuilt the votes and read 20 labels. It found no leak, no wrong score and no wrong number. 8 general questions and 10 gold queries of `val` also occur in `train`; without these 13 questions the scores are 65.2 and 77.2.

| Finding | What we did |
|---|---|
| Five sentences claimed too much: about faulty gold queries, what the methods have in common, the value of different prompts, similar examples, and the size of the gain from more data | corrected with numbers |
| The rule for choosing the method had moved from train to `val` without saying so | said openly |
| The draft of the final test plan left out the official evaluator, the vote of 5 prompts, exact settings, and what happens if a bug is found | added before dev was opened |
| Dev could be used without its list of related databases, and the plan could be changed after opening without notice | both now stop with an error |
| `vote.py` did not notice voters from different models; `self_correct.py --rounds 0` did not save the adapter | fixed; no saved run is affected |

### What failed along the way
- **The laptop slept for 7 hours in the first night.** Each training kept it awake, but in the second between two trainings Windows went to sleep. `scripts/stay_awake.py` now covers the whole chain.
- **Out of memory twice**, because the browser also uses the GPU. A failed batch is now repeated once after freeing memory, with the same content, so that the answers stay the same.
- **A resumed training is not bit for bit the same** as an uninterrupted one: a loss of 0.2309 instead of 0.2308 in our test, and small differences in the matrices.

## Step 6: final test on Spider dev

### Result in short
- **From 65.6 to 79.2% on questions that nothing was tuned on: +13.6 points [8.9, 17.9].** This compares the fine-tuned model with "first answer that finds something" to one answer of the original model. Invalid SQL falls from 16.7 to 1.7%.
- **Fine-tuning (+9.8 [5.6, 13.8]) and second chances (+8.2 [4.8, 10.8]) help about equally.** Their difference is within the noise: 1.5 [−2.2, 5.4]. Second chances have two parts that overlap: a rule that repairs table aliases brings +2.8 [1.8, 3.7] alone, and asking again +7.5 [4.2, 10.3] alone. Fine-tuning needs only one answer for its gain. Together they bring less than the sum, because they partly fix the same questions.
- **RAG does not raise the accuracy of a single answer.** Similar examples: −1.1 [−4.7, 2.0] for the original model, −3.8 [−8.1, −0.3] for the fine-tuned one, which never saw examples in its training prompts. Only the best 5 tables: +0.2 [−1.2, 2.5] and −0.7 [−1.2, −0.3]. As *other* prompts for a second try they are still part of the chosen system.
- **The gain on dev is smaller than on `val`** (+13.6 instead of +17.3).
- **Some right answers are luck, but the gain does not come from them.** At least 47 right answers of the baseline and 23 of the final system come from a wrong query. Without them the scores are 61.0 and 77.0. Some points are for wrong gold results, most of them in `flight_2`. With this database repaired, and without points for repeating a mistake of the gold query, the scores are 61.4 and 76.9.

### Decisions
| Question | Choice | Rejected |
|---|---|---|
| How to protect the test | Write the plan first (`data/splits/final_plan.json`), then open dev. The code checks the plan's hash | Promise not to tune. Nobody could check that |
| What to run | Every method with both models, 18 variants | Only the winner: it would not show what each part brings |
| Questions | All 1,034, 20 databases. All gold queries run | Leaving out faulty gold queries: we would decide after seeing the answers |
| Related databases | Kept, and results also shown without them | Removing them: the score could no longer be compared with others |

Every variant ran once, in one go of about 1.5 hours, without a crash. Nothing was changed afterwards.

### All variants
| Model | Method | Accuracy | Difference to the baseline | Difference to one answer of the same model | Invalid SQL | Answers per question |
|---|---|---|---|---|---|---|
| original | **one answer (baseline)** | **65.6** [55.9, 75.6] | | | 16.7% | 1 |
| original | only the 5 best tables | 65.8 [55.9, 75.7] | +0.2 [−1.2, 2.5] | +0.2 [−1.2, 2.5] | 16.0% | 1 |
| original | 3 random examples | 65.3 [55.1, 75.9] | −0.3 [−3.0, 2.6] | −0.3 [−3.0, 2.6] | 17.3% | 1 |
| original | 3 similar examples | 64.5 [55.6, 73.4] | −1.1 [−4.7, 2.0] | −1.1 [−4.7, 2.0] | 19.5% | 1 |
| original | alias rule, then retry with hint | 70.1 [60.6, 80.2] | +4.5 [2.9, 6.9] | +4.5 [2.9, 6.9] | 8.4% | 1.29 |
| original | first that finds something | 73.8 [65.3, 82.3] | +8.2 [4.8, 10.8] | +8.2 [4.8, 10.8] | 3.6% | 2.11 |
| original | vote, all 9 | 74.2 [64.8, 83.3] | +8.6 [6.5, 10.4] | +8.6 [6.5, 10.4] | 3.6% | 9 |
| original | vote, all 9, empty results last | 74.9 [66.4, 83.2] | +9.3 [5.6, 12.1] | +9.3 [5.6, 12.1] | 3.6% | 9 |
| original | vote, 5 prompts, empty results last | 72.5 [63.3, 81.5] | +7.0 [4.0, 9.5] | +7.0 [4.0, 9.5] | 6.1% | 5 |
| fine-tuned | one answer | 75.3 [65.2, 85.6] | +9.8 [5.6, 13.8] | | 9.2% | 1 |
| fine-tuned | only the 5 best tables | 74.7 [64.6, 84.9] | +9.1 [4.7, 13.2] | −0.7 [−1.2, −0.3] | 9.4% | 1 |
| fine-tuned | 3 random examples | 73.1 [64.2, 82.0] | +7.5 [3.4, 11.7] | −2.2 [−4.9, 0.3] | 10.3% | 1 |
| fine-tuned | 3 similar examples | 71.6 [63.2, 80.7] | +6.0 [0.5, 10.7] | −3.8 [−8.1, −0.3] | 11.9% | 1 |
| fine-tuned | alias rule, then retry with hint | 76.8 [67.4, 86.5] | +11.2 [6.7, 15.5] | +1.5 [0.4, 2.7] | 5.0% | 1.17 |
| fine-tuned | **first that finds something (chosen)** | **79.2** [70.8, 87.5] | **+13.6** [8.9, 17.9] | +3.9 [1.0, 6.8] | 1.7% | 1.84 |
| fine-tuned | vote, all 9 | 78.8 [69.7, 87.7] | +13.2 [8.8, 17.5] | +3.5 [1.2, 6.0] | 1.7% | 9 |
| fine-tuned | vote, all 9, empty results last | 79.3 [70.9, 87.5] | +13.7 [8.8, 18.1] | +4.0 [0.9, 6.7] | 1.7% | 9 |
| fine-tuned | vote, 5 prompts, empty results last | 78.2 [69.9, 86.3] | +12.7 [7.8, 17.0] | +2.9 [−0.1, 5.6] | 3.1% | 5 |

The methods from "alias rule" on repair the aliases of every answer. Intervals come from a bootstrap over the 20 databases. They are wide for a single score, because databases differ much in difficulty, and narrower for differences on the same questions. With 18 variants, one interval may miss 0 by luck. The main question was fixed before. Not in the plan, added after the results: how much the methods overlap, the alias rule and asking again on their own, the scores without seen questions, agreement as a signal, the altered copies, and the error analysis.

### The ablation: what does each part bring?
| | one answer | first that finds something | gain |
|---|---|---|---|
| original model | 65.6 | 73.8 | +8.2 [4.8, 10.8] |
| fine-tuned model | 75.3 | 79.2 | +3.9 [1.0, 6.8] |
| gain from fine-tuning | +9.8 [5.6, 13.8] | +5.4 [2.7, 8.4] | **both: +13.6** [8.9, 17.9] |

**"First that finds something" contains two ideas: the alias rule and asking again.** The plan had only both together, so at first we gave the whole gain to asking again. A review noticed it. We then gave the rule its 2.8 points and asking again the rest, 5.4. The next review showed that this is wrong too: the rest depends on which part you count first. So here are both alone, computed from the saved answers:

| | one answer | alias rule only | asking again only | both |
|---|---|---|---|---|
| original model | 65.6 | 68.4, +2.8 [1.8, 3.7] | 73.1, +7.5 [4.2, 10.3] | 73.8, +8.2 [4.8, 10.8] |
| fine-tuned model | 75.3 | 76.1, +0.8 [0.0, 1.8] | 78.9, +3.6 [0.7, 6.5] | 79.2, +3.9 [1.0, 6.8] |

They overlap because a query with a wrong alias does not run: the rule repairs it, or the next answer replaces it. If answers are asked again anyway, the rule adds 0.7 [−0.1, 1.5] and 0.3 [0.0, 1.0] points. It mainly saves answers, 2.11 instead of 2.31 per question. The rule brings the fine-tuned model less. This fits step 5, where wrong aliases fell from 34 failures to 7. Fine-tuning beats the original model with the rule alone by 7.0 points [3.0, 10.8].

- **The two overlap by 4.4 points [1.6, 6.9].** Of the 156 baseline failures that fine-tuning fixes, second chances also fix 70. In 59 of these 70 the baseline's query did not run.
- **Every method also breaks something.** Fine-tuning breaks 55 answers that were right. The final system fixes 189 and breaks 48.
- **Second chances do little harm.** With the fine-tuned model they fix 49 questions and break 9. In all 9 the gold query returns nothing, and the method prefers an answer that finds something. In 6 of them, all in `flight_2`, the gold query is at fault: it finds nothing because of a space in the stored codes and city names. So at most 3 are real losses.
- **For the fine-tuned model "first that finds something" is as good as the full vote:** the vote is 0.1 points better [−0.4, 0.5], with 9 instead of 1.84 answers. This confirms the choice made on `val`. For the original model the vote is slightly better, +1.1 [0.2, 1.9].

### Was `val` a good guide?
| | `val` | dev |
|---|---|---|
| baseline | 65.6 | 65.6 |
| fine-tuned, one answer | 77.5 (+11.9) | 75.3 (+9.8) |
| original, first that finds something | 73.3 (+7.7) | 73.8 (+8.2) |
| fine-tuned, first that finds something | 82.8 (+17.3) | 79.2 (+13.6) |

The big conclusions hold: fine-tuning helps, second chances help, examples do not. On `val` fine-tuning looked clearly stronger than second chances, on dev it does not. But the final method gained 3.7 points less. The rank, the save point and the method for the fine-tuned model were chosen on `val`, so its score there may partly be luck. The databases are different too, and the intervals overlap, so we cannot say how much each explains. This is why the final number comes from dev.

### Is the score inflated or deflated?
**Related databases.** Five dev databases resemble a training database. On these the final system gains more, +18.4 [11.5, 26.9], than on the others, +11.0 [4.9, 17.4]. Almost half of the net gain (67 of 141 questions) comes from this third of the questions. The baseline is also weaker there and has more to gain, so this does not prove that similar training data helped. For fine-tuning alone the two are close, +10.4 and +9.4. On databases without any relative the gain is clearly above 0:

| | 364 questions, related | 670 questions, not related |
|---|---|---|
| original, one answer | 55.8 | 70.9 [61.1, 81.1] |
| fine-tuned, one answer | 66.2 | 80.3 [69.5, 89.5], gain +9.4 [4.9, 14.7] |
| original, first that finds something | 66.8 | 77.6 [69.2, 86.0], gain +6.7 [2.2, 10.8] |
| fine-tuned, first that finds something | 74.2 | 81.9 [72.9, 89.7], gain +11.0 [4.9, 17.4] |

**Seen questions.** 5 dev questions also occur in train. Without them: 65.4 and 79.1. The original Qwen model may have seen Spider dev on the internet before we got it. We cannot check that. It would affect both models.

**The official Spider rules** give higher numbers, because they ignore a missing or needless `DISTINCT`:

| | Official rules | Official rules, `DISTINCT` counts | Ours |
|---|---|---|---|
| original, one answer | 66.3 | 65.6 | 65.6 |
| original, first that finds something | 74.7 | 73.8 | 73.8 |
| fine-tuned, one answer | 76.7 | 75.3 | 75.3 |
| fine-tuned, first that finds something | 80.6 | 79.2 | 79.2 |

**Without empty and without ambiguous gold results** the order stays the same: 64.7 → 79.8 and 67.3 → 80.0.

**Database not given.** The search among 160 databases finds the right one for 84.3% [78.0, 90.5] of the questions. Right database and right answer: 55.3% for the original model, 63.4% for the fine-tuned one, with one answer.

### How many right answers are luck?
Added after the test. It changes no answer and no score.

On one small database a wrong query can return the right result. So we made 60 altered copies of each of the 20 databases: a random part of the rows (at most 2,000 per table), keys that still fit together, and mixed-up values, including those that the gold queries look for. Every right answer ran again on the copies and was compared with the gold query there (`analysis/step6/altered.py`). The idea is that of test-suite accuracy ([Zhong et al., 2020](https://arxiv.org/abs/2010.02840)). Its official databases were not available: the download said "quota exceeded" on every attempt on 2026-12-25, and we did not want an unchecked copy.

**Would the copies notice a wrong query?** We tested them with changed gold queries that the real database does not notice:

| Change | Queries | Noticed |
|---|---|---|
| `WHERE` left out | 24 | 18 |
| `ORDER BY` left out | 30 | 28 |
| opposite order | 6 | 6 |
| `LIMIT` left out | 4 | 4 |
| `DISTINCT` added or left out, where it can matter | 200 | 149 |
| `DISTINCT` added or left out, where it never matters | 265 | 0, as it should be |
| written differently, same meaning | 746 | 0, as it should be |

This test has no needless joins, wrong columns or wrong values, although the model makes such mistakes too. For 31 of the 1,034 questions, the gold query finds something on fewer than 5 usable copies, so a mistake there easily stays hidden.

**Another result on a copy is not yet a mistake.** 197 different answers differ on at least one copy. Two readers read all of them by written rules (`altered_codebook.md`). They were not told which model an answer came from, but the style often shows it: whether `count(` is in small letters is enough to guess it for 162 of 196. The readers agree on 193 (kappa 0.97). We decided the other 4 in favour of the answer, because the question allows both meanings.

| Label | Answers | Example |
|---|---|---|
| right by luck | 89 | the total of all visits, although the question asks for the most tickets "at once" |
| only treats equal names or repeated rows differently | 78 | grouped by name and not by id |
| the same thing in other words | 16 | the country code `ABW` for Aruba |
| another reading that the question allows | 8 | the "likes that Kyle has": given or received? |
| the gold query is the wrong one | 6 | "at least 10" tested as `> 10` |

| | Right | of these by luck, at least | Right without luck | Difference to the baseline |
|---|---|---|---|---|
| original, one answer (baseline) | 678 (65.6%) | 47 | 61.0 [52.0, 70.7] | |
| original, first that finds something | 763 (73.8%) | 55 | 68.5 [60.0, 77.4] | +7.4 [4.4, 9.9] |
| fine-tuned, one answer | 779 (75.3%) | 24 | 73.0 [63.3, 83.0] | +12.0 [7.6, 16.3] |
| fine-tuned, first that finds something | 819 (79.2%) | 23 | 77.0 [68.5, 85.7] | **+16.0** [11.6, 19.9] |

- **The gain does not come from luck.** Without the lucky answers it is +16.0 instead of +13.6, because the baseline is lucky twice as often as the final system.
- **Most of this difference comes from one database.** In `flight_2`, 28 right answers of the baseline are luck and 9 of the final system. In the other 19 databases it is 19 and 14. Without `flight_2` the gain is +14.8 with the lucky answers and +15.3 without them.
- **Without luck, fine-tuning alone is ahead of second chances alone** by 4.5 points [0.5, 9.6], but without `flight_2` only by 3.1 [−0.2, 7.2]. By the normal score the difference is within the noise. We looked at this only afterwards, so it is a hint and not a result.

**The copies cannot notice a mistake that the answer shares with the gold query,** because both change together. The fine-tuned model learned from the authors of Spider, so this could favour it. We looked for such points in two places (`analysis/step6/gold_mistakes.py`):

- **`flight_2`: most gold results are wrong.** 2,701 of its texts are stored with a stray space, such as `'Anthony '`. Without these spaces the gold query has another result for 50 of the 80 questions. For 48 of them it found nothing or counted 0 before, and any other query that finds nothing was right as well. The baseline has 45 points for such a result, the final system 41. On a repaired copy of the database, 48 answers of the baseline are right and 67 of the final system.
- **The other databases:** we read the question and the gold query wherever only one of the two systems is right, 223 questions. 7 points of the final system repeat a mistake of the gold query, and 2 of the baseline. One more answer of both does the same (`shared_mistakes.jsonl`). For example, a question asks for *types* of treatments and the gold query counts treatments. The baseline counts types and gets no point.

| | Baseline | Final system | Gain |
|---|---|---|---|
| normal score | 65.6 | 79.2 | +13.6 [8.9, 17.9] |
| `flight_2` repaired, the others without lucky answers | 61.7 [52.5, 71.2] | 77.7 [68.8, 86.4] | +16.0 [11.6, 19.9] |
| and without points for shared mistakes | 61.4 [52.3, 70.8] | 76.9 [68.0, 86.0] | +15.5 [11.1, 19.5] |

- **So 79.2% is not the share of right answers.** At least 49 of the 819 points are for a wrong result (41 in `flight_2`, 8 elsewhere), and 28 of the 215 failures are right results. We did not read the baseline's failures for this, so we do not correct the score for them. The main number stays 79.2, by the rules that were fixed before.
- **What this cannot tell:** all these numbers are minimums. A reviewer read 86 right answers of the baseline that the copies had not noticed, and found 3 more that are luck. All readers are the same AI model as the author, so they may share blind spots.

### By difficulty
| | Questions | Original, one answer | Original, first that finds | Fine-tuned, one answer | Fine-tuned, first that finds |
|---|---|---|---|---|---|
| easy | 248 | 85.9 | 88.3 | 90.3 | 92.7 |
| medium | 446 | 69.5 | 79.4 | 80.5 | 83.4 |
| hard | 174 | 49.4 | 63.2 | 63.2 | 70.1 |
| extra | 166 | 41.6 | 48.2 | 51.8 | 57.2 |

The number of tables that the gold query needs matters as much. With the final system the answer is wrong for 12% of the 575 questions with one table, 28% of the 393 with two, 50% of the 60 with three, and for all 6 with four.

Databases differ even more: 100% in `singer`, 55.4% in `car_1` and 55.0% in `world_1`. These last two hold 20% of the questions and 44% of the failures. The gain is not equal everywhere either: 16 databases improve, `flight_2` and `network_1` stay the same, and two get worse, `orchestra` by 1 of 40 questions and `museum_visit` by 3 of 18.

### Error analysis: all 215 failures of the final method, read one by one
Four readers, one part each, with the rules of step 2 (`analysis/step6/labels.jsonl`). A fifth read 50 of them again without seeing the labels: the same cause in 43 of 50 (kappa 0.84), and the same verdict on the gold query in all 50. All readers are the same AI model as the author, so they may share blind spots. In the review another one read 25 and would defend 23 causes and 24 verdicts. One label was changed after that, so that two questions with the same mistake have the same cause.

| Cause | Failures | Example |
|---|---|---|
| left out a table | 29 | joins a car's id directly with a model's id |
| the gold query is wrong, the returned result is right | 28 | the gold looks for `haiti`, the database has `Haiti` |
| wrong column or table | 23 | `Region = 'Africa'` instead of `Continent` |
| wrong counting, grouping or averaging | 21 | sums all bonuses instead of taking the largest one |
| extra or missing columns, repeats | 19 | a student once per enrolment |
| reasonable answer to an ambiguous question | 17 | "larger than any country": than one, or than all? |
| wrong or missing filter | 17 | "official language" asked, `IsOfficial` not checked |
| column used in a table that does not have it | 13 | `pet_type` instead of `PetType` |
| wrong sorting or limit | 12 | the largest rank number as "best rank" |
| "both", "never", "all" and the like | 9 | "without English" checked per row, not per country |
| wrong join columns | 9 | the wrong side of a friendship |
| other causes | 18 | |

- **45 of the 215 are acceptable answers** (faulty gold or ambiguous question). In 6 of the 28 with a faulty gold the result is right but the query is not quite. We do not add them to the score. Of the 819 right answers only the 69 that differ on an altered copy were read (see above).
- **59 failures (27%) have a faulty gold query**, nearly half of them in `car_1` and `world_1`. In `car_1`, `Horsepower` is stored as text: the "maximum" is the word `null` and the "minimum" is 100 instead of 46. Our model fails there as well, for reasons of its own.
- **Long chains of tables are the main weakness in `car_1`:** 16 of the 29 failures with a missing table are there. Its tables form a chain, from the country over the maker and the model to the single car. The model skips the middle ones and joins ids that have nothing to do with each other. Such a query runs, and most return rows that look normal. In the other databases no single cause stands out.
- **SQLite hides one mistake.** In 6 `world_1` answers a subquery names a column that its own table does not have. SQLite then takes the column of the outer query, the filter does nothing, and there is no error. The alias rule and the retry cannot notice this.
- **"Finds something" is a weak test.** In 10 failures the answer is a single 0, which counts as found. We did not change the rule: that idea comes from dev, and 23 of the 33 answers with a single 0 are right.

### Agreement as a confidence signal
| Voters that agree (fine-tuned, 9 voters) | Questions | Right |
|---|---|---|
| 9 | 688 | 92% |
| 7 or 8 | 155 | 65% |
| 5 or 6 | 76 | 54% |
| 1 to 4 | 97 | 45% |
| no answer runs | 18 | 0% |

If all voters agree, which is the case for two thirds of the questions, the answer is usually right. But not everywhere: in `world_1` only 66% of these answers are (56 questions).

The demo stops a vote as soon as it is decided, usually after 5 answers. Its page has three levels (`analysis/step7/agreement.py`). We chose them on `val`, and the page shows the shares of dev:

| Of the answers that were asked for | Questions, `val` | Right, `val` | Questions, dev | Right, dev |
|---|---|---|---|---|
| all agree | 680 | 93% | 748 | 89% |
| at least 80% agree, but not all | 117 | 82% | 85 | 68% |
| fewer agree | 218 | 56% | 183 | 51% |

On dev it matters whether the common result is empty: 90% are right if all answers find the same rows (709 questions), but only 74% if all find nothing (39). On `val` both shares were 93%, and 6 of the 10 wrong empty results on dev come from one database (`world_1`), so this may be chance. The page does not treat these cases differently.

### Limits
- One model, one benchmark, one training run with one seed. Another seed would give a slightly different score.
- Spider databases are small and clean, and the questions often use the names of the columns. Real company databases are harder.
- "RAG does not help" holds for a single answer of this model, these prompts and Spider's rules, where no example comes from the same database. With solved questions about the *same* database it could be different.
- Test-suite accuracy with the official databases was not run, because they could not be downloaded. Our own altered copies show at least 23 lucky answers of the final system. The official ones could show more.
- Time was measured on `val` only (step 5).

### Review findings
A fresh subagent rescored the four main runs with its own comparison: the same verdict on every question. It rebuilt the votes, the prompts of both models and the intervals, and checked settings, examples, training data and file times against the plan. It found no leak, no wrong score and no wrong number in the tables. It did find sentences that claimed too much. We recomputed its numbers and corrected the text.

| Finding | What we did |
|---|---|
| "Fine-tuning helps most" is within the noise | now "about equally" |
| Almost half of the gain comes from the five related databases, which the text played down | both gains shown |
| "RAG does not help" left out that the fine-tuned model never saw such prompts, and that these prompts are part of the final system | said |
| The answers that a method breaks were not mentioned, and most of the "harm" of second chances is faulty gold | numbers added |
| 13 answers "with 0 or NULL" count as found: NULL does not | corrected to 10 |
| The demo rarely shows "9 of 9 agree", because it stops early | numbers for the demo added |
| Analyses that were not in the plan were not marked | said |

## Step 7: demo

### Decisions
| Question | Choice | Rejected |
|---|---|---|
| Framework | FastAPI and one plain page: HTML, CSS and JavaScript without a build step | Streamlit and Gradio: quicker to write, but every step of an answer should appear while it happens, and both decide much of the layout |
| Transport | One JSON line per event over a normal request | WebSockets: only needed if the page also sends data during an answer |
| Method | "First that finds something" by default, the vote as an option | Only the vote: even with early stop about 3 times slower on average, and not more accurate |
| Stopping the vote | As soon as no later answer can change the result | Always 9 answers |
| What to show | Question, chosen database and tables, solved examples, every attempt, SQL, result, agreement | Only SQL and result: it would hide how the system works |

- **The app uses the same code as the measurements** (`src/querylift/assistant.py`). With the saved answers of the model it returns the same final query as the final test, for all 1,034 questions, both models and both methods; a test repeats this for a sample. One difference is left: questions are answered one at a time and not in batches, so rounding can change an answer now and then.
- **Without a given database it is less accurate** than 79.2%, because the search has to find the right one first.
- **Safety:** the server only listens on this computer, and only to the names `127.0.0.1` and `localhost`. Every query, also one typed by the user, goes through the read-only executor with a limit of 5 seconds. `DELETE` and `DROP` are refused. One gap remains: SQLite cannot be interrupted inside a single function call, so a query that searches through a text of millions of characters can run for minutes. It cannot write anything either.
- **Checked in a browser** with the real model: finding the database, both methods, an own query, a refused `DELETE`, a question without a result, a phone screen, dark mode. No script errors. `tests/test_browser.py` repeats most of this with a model that gives fixed answers.

### The public website
The demo needs a GPU, so it cannot simply be put on a free web host. `docs/` holds a website that can.

| Option | Why (not) |
|---|---|
| **Saved answers, SQL runs in the visitor's browser** (chosen) | Free, always online, and shows all 1,034 test answers, also the wrong ones. Visitors cannot ask their own questions |
| The model on a free server without a GPU | Own questions would work, but slowly. We did not measure how slowly |
| The model in the visitor's browser | Every visitor would have to download the model first, 3 GB in 16 bits |
| A tunnel to the laptop | Own questions at full speed, but only while the laptop is on, and it opens the laptop to the internet |

- **The numbers cannot drift away from the results.** `scripts/build_site.py` takes answers, scores and notes from the saved runs. It stops if a result that is typed in the page's text does not match them, or if the text has a decimal or a percentage that no run gives. A test builds the website again and compares every file (`tests/test_site.py`).
- **The browser agrees with our evaluation.** We ran every different query of the website in the browser: all attempts of the system, the original model's answers and the reference queries, 2,056 in total for the 19 databases that run there. 1,745 return the same rows in the same order as in Python, and the same 311 do not run. The last database, `wta_1`, has 100 MB, so the results of its 107 queries are saved in the page.
- Edited queries work on a copy in the visitor's own browser and are stopped after 5 seconds. A new query also stops the one before.
- **Tested in Edge, Firefox and WebKit** (the engine of Safari) with `tests/test_browser.py`: all 1,034 questions open, and what the page says about each of them is what the saved runs give: verdict, notes, attempts and result. So do the filters and the chart. Endless queries are stopped, and files that did not load are loaded again. The Back button, the keyboard, a page 320 px wide and a browser without JavaScript work too. We had no real iPhone and no screen reader.

### Review findings
Two fresh subagents: one read and attacked the demo, `README.md` and the explanations, the other the website. They confirmed the prompts of all 9 voters, the numbers in `README.md`, the data of the website and that no query can write. They also found real mistakes:

| Finding | What we did |
|---|---|
| **Website: 423 of the 1,034 questions did not open.** The page looked for the table `has_pet`, but it is called `Has_Pet` | fixed 8.5 hours after the site went online; a test compares the names, and a browser has opened every question |
| **The gain from "asking again" contained the alias rule** | split everywhere, see step 6 |
| Demo: closing the page during an answer blocked all later questions, because the unfinished answer kept the lock on the GPU | the lock is only held while the model writes; tested with a real server and closed connections |
| Demo: the vote could stop on empty results, although a later answer could still win. 6 of 1,034 answers differed from the measured method (78.9 instead of 79.3%) | fixed, also in the scripts of steps 4 and 5; times and agreement computed again |
| Website: after an endless query, the next question seemed to fail | a new query replaces the old one |
| Setup on a new computer: the training script did not find the original model | `scripts/download_model.py`, and clear messages if a file is missing |
| Demo: every query ran again for each new vote | results are remembered during a question. For the slowest question of `baseball_1`, running and comparing the queries takes 2.7 s instead of 17.6 s |
| Sentences that said too much or too little: "stops after 5 seconds", "RAG did not improve a single answer", "we read all failures" (an AI model did), why rank 16 is best | corrected |
| Keyboard, screen reader, weak borders, infinite numbers, messages when a file does not load | corrected |

**Second round.** Two more fresh subagents checked these corrections: one the demo and the website, the other every claim in the texts. All main numbers held. They found:

| Finding | What we did |
|---|---|
| **"2.8 points from the rule and 5.4 from asking again" depends on which of the two is counted first** | both also measured alone, steps 4 and 6 corrected |
| "Long chains of tables are the main weakness" is only true for `car_1` | corrected, and accuracy by number of tables added |
| The 89, 68 and 51% for agreement hold only if the right database is given | said in `README.md` and by the demo |
| After a repetition of the final test, `table.py` would have failed: two runs were never made | `final_test.py` makes them. In a copy it rebuilt the 12 runs that need no GPU, with the same answer and verdict for every question |
| Demo: the late result of an older query replaced a newer one | only the newest counts, as on the website |
| Demo: several connections broken off at once stopped the server from listening, a fault of the usual event loop on Windows | another event loop |
| 10 of 25 mistakes that the reviewer built into a copy passed all tests | tests added, also in a real browser. Of 27 mistakes that we then built in, every one was noticed, two of them only after we had sharpened the tests |

**Third round.** Two more fresh subagents: one checked the analysis of lucky answers, the other the website, the demo and the tests. The scores, the intervals and the labels held. They found:

| Finding | What we did |
|---|---|
| **15 of 22 other mistakes that the reviewer built in passed all tests**, for example "right" and "wrong" swapped next to an answer | the browser tests now compare everything that the page says about each question, the filters and the chart with the saved runs. All 22 are noticed now, and 13 more that we built in |
| **"For the final system, luck and faulty gold queries roughly balance" was wrong.** It left out the points for a wrong gold result, at least 49 | sentence removed, points counted, see step 6 |
| The altered copies cannot notice a mistake that the answer shares with the gold query, and this favours the fine-tuned model | such answers searched by reading; without them the gain is +15.5 instead of +16.0 |
| Most of the difference in luck comes from `flight_2`, and the text did not say so | said, with the numbers without this database and with a repaired copy |
| The test for the server that stops listening did not notice the old event loop in 9 of 9 tries | the connections are now broken off while the server is busy. The test notices the old loop in 10 of 10 tries and passes with the new one |
| Demo: the old result and "5 of 5 answers agree" stayed on the page while an own query was running | both disappear as soon as a query starts |
| Website: the original model's 47 lucky answers were not mentioned, and visitors could not list the lucky ones | number and filter added |
| "Every number in the page's text is checked" was not true for whole numbers | more of them are checked, and the text now says what is checked |
| One method had two names, some notes were hard to follow | corrected |

### What failed along the way
- **The website was broken for 41% of the questions, and our checks had passed.** We had compared all 2,056 queries with Python, but never opened every question on the page. The test looked at the part that seemed difficult, not at what a visitor does. A browser test now opens all 1,034.
- **Our tests only knew mistakes that we had thought of ourselves.** After the second review we built 27 mistakes into copies of the project, and the tests noticed every one. Then a fresh reviewer built in 22 others, and 15 passed. The author of a test looks where the test already looks.
- **A second build of the website on a busy computer said "timeout" for a query that needs less than 2 seconds.** The published data was right. The build now allows the 30 seconds of the evaluation, and it stops if a query ends differently than in the saved run.
- **A test with random text found a crash in one of the last runs.** A number in the place of a column name (`a.0`) stopped two functions that analyse queries. The demo and the website do not use them. No result is affected: all 28,836 different queries of this project give the same as before the correction.
- **We corrected one claim twice.** First the whole gain went to asking again, then the rule got its share and asking again the rest. Both were wrong, because the two overlap. Only measuring each part alone settled it.
- The search model ran out of memory next to the main model, because it embedded all solved questions at once. It now takes 8 at a time.
- The code font drew `>=` as `≥`, which is not SQL. The page now switches such signs off.
- **Six tests failed on a fresh copy of the project** instead of being skipped, because they looked for the wrong file to see whether the data is there. We found it by running the tests in a copy without the downloaded data.

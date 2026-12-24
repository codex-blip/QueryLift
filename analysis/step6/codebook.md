# Root causes of wrong answers

For every failure, choose the ONE cause that best completes the sentence "the answer would have been right if the model had not …". If several things are wrong, choose the decision you would have to fix first. Put another serious mistake in `second` (or null).

| Cause | The model … | Example |
|---|---|---|
| `alias_swap` | chose the right column, but wrote it with the wrong alias or table name | `SELECT T2.name FROM club AS T1 JOIN member AS T2`, where `name` is in `club` |
| `column_not_there` | used a column in a table that does not have it, or a table or column that does not exist, although the schema was in the prompt | `SELECT name FROM candidate`, where names are in `people` |
| `missing_table` | left out a table that the answer needs; the query runs | average age of gymnasts, but from `people` without joining `gymnast` |
| `extra_join` | joined a table that is not needed, which changes the rows, or whose alias is then used by mistake | counting documents, joined with `expenses` |
| `wrong_join` | used the right tables, but connected them with the wrong columns | `ON T1.id = T2.id` instead of `T1.id = T2.club_id` |
| `wrong_column` | used an existing column or table that does not mean what the question asks | "highest building" sorted by number of floors instead of height |
| `guessed_code` | wrote a code or id that it cannot know, instead of looking it up by its name in the other table | `team_id = 'BS1'` instead of joining `team` on the team's name |
| `wrong_value` | wrote a value differently from the database | `'Female'` instead of `'F'`, `'clothes'` instead of `'Clothes'`, `IS NULL` where the database stores an empty text |
| `wrong_condition` | wrote a wrong, missing or additional filter, with the right columns | "at least 3" as `> 3` |
| `set_logic` | translated "both", "neither", "never", "without", "or", "all" wrongly | "both A and B" as `x = 'A' OR x = 'B'` |
| `aggregation` | grouped, counted, summed or averaged the wrong thing, or not at all | counting rows instead of different people |
| `order_limit` | sorted by the wrong thing or in the wrong direction, or used a wrong or missing `LIMIT` | "the oldest" without `LIMIT 1` |
| `output_shape` | found the right rows, but returned extra, missing or merged columns, or listed the same thing several times | also returns the count that it sorted by; the same teacher once per student |
| `dialect` | used syntax or a function that SQLite does not have | `TOP 3` |
| `gold_wrong` | answered correctly; the gold query does not answer the question | the question asks about "cumin", the gold looks up "sesame" |
| `ambiguous` | gave a reasonable answer to a question that can be read in more than one way | "show the details of all visitors": one column or all of them |
| `other` | none of the above (explain in the note) | |

Rules for hard cases
1. The gold query is one correct answer, not the only one. Compare meaning and results, not text. Run your own query when you are not sure.
2. `alias_swap` or `column_not_there`: if the column exists in a table that the query already uses at that place, it is `alias_swap`. Otherwise it is `column_not_there`.
   But look past the error message: imagine the wrong name repaired. If the query would still be wrong, label what is still wrong and put `alias_swap` or `column_not_there` in `second`. Example: an unneeded table is joined, and then its alias is used by mistake. Without the join there would be no mistake, so the cause is `extra_join`.
3. `missing_table` is for queries that run. If the query fails because the column's table is missing, it is `column_not_there`.
4. `output_shape` only if the rows are right once columns or repeats are fixed.
5. Repeats: if the model lists the same thing several times and a person would list it once, it is `output_shape`. If the model removed repeats that the gold keeps, or the other way round, and the question gives no hint, it is `ambiguous`.
6. If the gold query is wrong, but the model's answer would also be wrong for a corrected gold query, label the model's mistake and put `gold_wrong` in `second`.
7. Ties: if the model's answer is one of several equally correct ones ("the most common" with two winners), it is `ambiguous`.
8. `gold_wrong` and `ambiguous` need a reason that a careful person would accept. When in doubt, look for the model's mistake.
9. Say what is wrong in the note in at most 20 words, naming the table, column or value.

`gold_faulty` in `labels.jsonl` is true if the gold query does not answer its question, no matter what the model did. This includes gold queries that return a column nobody asked for.

## Step 6
The readers of step 6 worked with exactly this text, including the changes below, which come from step 2. The ids below are from step 2 too. One label was changed after the review: dev-00893 from `wrong_column` to `wrong_join`, because dev-00892 has the same mistake.

## Changed after the reading of step 2
The readers worked with the text above, except for these points, which came from their comments and from the review. `labels_raw.jsonl` has their labels before the changes, `labels.jsonl` the final ones.
- `guessed_code` is new. The readers had used `missing_table` for it in 22 failures, four times with `wrong_value` in `second`, which is now empty there. In 03697, `second` changed from `wrong_value` to `guessed_code`.
- `extra_join` now says what the example in rule 2 already said: it also covers a join that does no harm by itself, if the alias of the unneeded table is then used by mistake.
- `gold_faulty` is new, because `second` often had to hold a mistake of the model.
- 05589 changed from `gold_wrong` to `wrong_value` (rule 6): the gold query is wrong, but so is the model's answer.
- 03701 and 04509 changed from `ambiguous` to `wrong_column`: they return an id or a code where the question asks for the thing itself.

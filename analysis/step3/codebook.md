# Causes of changed answers (step 3)

Every `val` question whose answer is right without examples and wrong with 3 examples (`embed_masked`), or the other way round, gets one label. One JSON object per line: `{"id": …, "cause": …, "note": …}`, the note in at most 25 words of simple English.

## Right without examples, wrong with them
First ask whether `lucky_before` or `gold_or_ambiguous` applies. If not, choose the first other cause that fits. (Clarified after the reading: "the first that fits" would never reach these two. Reader A had worked this way, reader B had used neither.)

| Cause | Meaning |
|---|---|
| `copied_name` | the query uses a table, column or value that stands in a shown example and is wrong here |
| `name_from_question` | it invents a name built from the words of the question, or shortens a real name; the name is in no shown example |
| `copied_structure` | names are fine, but it takes over the structure of an example (its joins, or the lack of joins, `GROUP BY`, `DISTINCT`, order, extra or missing columns) where it does not fit |
| `column_from_wrong_table` | an existing column is read from a table that does not have it, or with the wrong alias, and no example explains it |
| `other_logic` | any other mistake |
| `lucky_before` | the answer without examples was wrong in its logic and right only by luck |
| `gold_or_ambiguous` | the new answer is acceptable; the gold query is faulty or the question has several right answers |

## Wrong without examples, right with them
If a needless join and a wrong alias disappear together, choose `simpler`.

| Cause | Meaning |
|---|---|
| `learned_structure` | a shown example has the operation or structure that was missing (`EXCEPT`, `INTERSECT`, `GROUP BY … HAVING`, subquery, …) |
| `simpler` | a needless join, column or `DISTINCT` is gone |
| `right_names` | the wrong column, table or alias is now right, and no example explains it |
| `other` | any other reason |
| `lucky_now` | the new answer is wrong in its logic and right only by luck |
| `gold_or_ambiguous` | the old answer was acceptable as well |

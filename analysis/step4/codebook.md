# Why step 4 fails (val)

One JSON object per line: `{"id": …, "cause": …, "note": …}`, the note in at most 25 words of simple English. Judge each question by reading it. If two causes fit, take the first in the table.

## The vote chose a wrong answer although a voter had a right one (`file: vote`)
| Cause | Meaning |
|---|---|
| `gold_or_ambiguous` | the chosen answer is acceptable; the gold query is faulty or several answers are right |
| `right_by_luck` | the right candidates are wrong in their logic and match only by accident |
| `shared_misreading` | most voters misunderstand the question or the logic in the same way |
| `shared_wrong_name` | most voters use the same wrong table, column or value |
| `output_form` | right rows, but extra or missing columns, or duplicates |
| `split_right_votes` | the right answer lost only because its votes were divided among different results, or by a tie |
| `other` | any other reason |

## A failed query that stayed wrong after the retry with a hint (`file: retry`)
| Cause | Meaning |
|---|---|
| `gold_or_ambiguous` | the new answer is acceptable |
| `repeated` | the model wrote the same query again, or changed only names of aliases or the format |
| `needs_table` | the new query is still invalid because a needed table is not joined, although the hint names it |
| `new_error` | the hint was followed, but the query now fails for another reason |
| `wrong_now` | the query runs, but its logic, columns or tables are wrong |

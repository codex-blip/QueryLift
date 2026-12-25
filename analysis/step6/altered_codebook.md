# Right by luck? Rules for reading

Every answer here has the right result on the real database, and another result than the gold query on at least one altered copy of it (`altered.py`). Is the query right, and only the made-up data unusual? Or was the right result luck?

**The question to ask:** would a careful colleague accept this query as the answer to this question, for any data that this database could really hold?

| Label | When |
|---|---|
| `luck` | No. The query does something else than the question asks, and the real data hides it. For example: a filter or a join on the wrong column, a missing condition, a sum in place of the largest value, a needless join that loses or repeats rows as soon as the data is different, a column that `GROUP BY` leaves undefined, or both results are empty or 0 for different reasons |
| `repeats` | Yes. It differs from the gold query only in how it treats equal names or repeated rows, and the question does not say which is meant. For example: grouped by name and not by id, a name listed once and not several times, `NOT IN` by id and not `EXCEPT` by name, a subquery that expects one row for a name. This last one is `luck` if the real data already has several rows for it (Aberdeen has two airports), or if the value is a kind and not a name (`cat`) |
| `same_thing` | Yes. It uses another column or value that means the same in the real world or in this database, for example the country code `ABW` for Aruba |
| `gold_worse` | Yes, and it is the gold query that does not do what the question asks |
| `other_reading` | Yes. The question allows both meanings, and it is not about repeats |

Rules for doubtful cases:
- If the question says "different", "distinct" or "unique" and the query does not take care of it, that is `luck`.
- If the query has a mistake *and* the gold query has one too, decide by the query alone: a query that does not do what the question asks is `luck`.
- A tie ("the most", and two are equal) is never a reason for `luck`. The copies leave such cases out.
- The copies are artificial: names repeat, and facts such as country and code no longer fit together. This alone is no reason for `luck`.

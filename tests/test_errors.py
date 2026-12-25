"""Each failure gets exactly one category. The queries are shortened versions of real failures."""
import sqlite3
from dataclasses import asdict

import pytest

from querylift.errors import CATEGORIES, categorise
from querylift.evaluator import score_prediction


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "clubs.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE club (clubid INT PRIMARY KEY, clubname TEXT, city TEXT);
        CREATE TABLE member (clubid INT, stuid INT);
        CREATE TABLE student (stuid INT PRIMARY KEY, fname TEXT, sex TEXT, age INT);
        INSERT INTO club VALUES (1, 'Chess', 'Oslo'), (2, 'Go', 'Rome'), (3, 'Tennis', 'Oslo');
        INSERT INTO student VALUES (10, 'Ann', 'F', 20), (11, 'Bob', 'M', 21), (12, 'Cy', 'M', 22);
        INSERT INTO member VALUES (1, 10), (1, 11), (2, 11), (3, 12);
    """)
    conn.commit()
    conn.close()
    return path


CASES = [
    ("wrong alias",
     "SELECT T1.clubname FROM club AS T1 JOIN member AS T2 ON T1.clubid = T2.clubid",
     "SELECT T2.clubname FROM club AS T1 JOIN member AS T2 ON T1.clubid = T2.clubid"),
    ("wrong alias",  # here the joined table has the column
     "SELECT fname FROM student", "SELECT T1.fname FROM member AS T1 JOIN student AS T2 ON T1.stuid = T2.stuid"),
    ("wrong alias",  # upper and lower case do not matter
     "SELECT clubname FROM club", "SELECT M.CLUBNAME FROM Club C JOIN Member M ON C.clubid = M.clubid"),
    ("wrong alias",  # an alias that does not exist, but the column does
     "SELECT clubname FROM club", "SELECT T3.clubname FROM club AS T1 JOIN member AS T2 ON T1.clubid = T2.clubid"),
    ("wrong alias",  # a subquery in WHERE also sees the tables of the query around it
     "SELECT fname FROM student", "SELECT fname FROM student AS T1 WHERE EXISTS (SELECT 1 FROM member AS T2 WHERE T2.age > 20)"),
    ("wrong alias",  # two tables can own the column here, so T2.clubid = T1.stuid may just need another alias
     "SELECT clubname FROM club", "SELECT T3.clubname FROM member AS T1 JOIN student AS T2 ON T2.clubid = T1.stuid JOIN club AS T3"),
    ("invented join key",
     "SELECT count(*) FROM club", "SELECT count(*) FROM club AS T1 JOIN student AS T2 ON T1.clubid = T2.clubid"),
    ("invented join key",  # SQLite names the column in the SELECT list first, but the join is the problem
     "SELECT count(*) FROM club", "SELECT T2.CLUBID FROM club AS T1 JOIN student AS T2 ON T1.clubid = T2.ClubID"),
    ("table not joined", "SELECT clubname FROM club", "SELECT T1.clubname FROM member AS T1"),
    ("table not joined",  # the subquery uses the right table, the place of the error does not
     "SELECT clubname FROM club", "SELECT T1.clubname FROM member AS T1 WHERE T1.clubid IN (SELECT clubid FROM club)"),
    ("table not joined",  # the same without an alias
     "SELECT clubname FROM club", "SELECT clubname FROM member WHERE clubid IN (SELECT clubid FROM club WHERE clubname = 'Go')"),
    ("table not joined",  # both parts of a UNION have their own tables
     "SELECT clubname FROM club", "SELECT T1.clubname FROM club AS T1 UNION SELECT T1.clubname FROM member AS T1"),
    ("table not joined",  # a subquery in FROM does not see the tables next to it
     "SELECT fname FROM student", "SELECT T1.fname FROM student AS T1 JOIN (SELECT T3.fname FROM member AS T3) AS T2"),
    ("table not joined", "SELECT clubname FROM club", "SELECT clubname FROM member"),
    ("invented name", "SELECT clubname FROM club", "SELECT club_title FROM club"),
    ("invented name", "SELECT clubname FROM club", "SELECT clubname FROM clubs"),
    ("other invalid", "SELECT clubname FROM club", "SELECT TOP 3 clubname FROM club"),
    ("other invalid", "SELECT clubname FROM club", None),
    ("other invalid", "SELECT clubname FROM club", "SELECT clubid FROM club JOIN member"),  # ambiguous column
    ("other invalid", "SELECT clubname FROM club", "DELETE FROM club"),
    ("output columns", "SELECT city FROM club GROUP BY city", "SELECT city, count(*) FROM club GROUP BY city"),
    ("output columns", "SELECT fname, age FROM student", "SELECT age FROM student"),
    ("output columns", "SELECT clubname FROM club ORDER BY clubname", "SELECT clubid, clubname FROM club ORDER BY clubname"),
    ("duplicates", "SELECT DISTINCT city FROM club", "SELECT city FROM club"),
    ("row order", "SELECT fname FROM student ORDER BY age DESC", "SELECT fname FROM student ORDER BY age"),
    ("wrong tables", "SELECT count(*) FROM club", "SELECT count(*) FROM member"),
    ("wrong tables",  # an extra column, but the rows are wrong too
     "SELECT count(*) FROM club", "SELECT count(*), 1 FROM member"),
    ("wrong values", "SELECT fname FROM student WHERE sex = 'F'", "SELECT fname FROM student WHERE sex = 'Female'"),
    ("wrong values", "SELECT fname FROM student WHERE sex = \"F\"", "SELECT fname FROM student WHERE sex = 'f'"),
    ("wrong values", "SELECT fname FROM student WHERE fname LIKE 'A%'", "SELECT fname FROM student WHERE fname LIKE 'a'"),
    ("wrong logic", "SELECT fname FROM student WHERE age > 20", "SELECT fname FROM student WHERE age > 21"),
    ("wrong logic",  # a missing filter, not a wrong value
     "SELECT fname FROM student WHERE sex = 'F'", "SELECT fname FROM student"),
    ("wrong logic",  # an extra filter
     "SELECT fname FROM student WHERE sex = 'M'", "SELECT fname FROM student WHERE sex = 'M' AND fname = 'Bob'"),
    ("wrong logic",  # the same text value in another place
     "SELECT count(*) FROM student WHERE sex = 'M'", "SELECT count(CASE WHEN sex = 'M' THEN 1 END) + 1 FROM student"),
    ("wrong logic", "SELECT fname FROM student WHERE age > 21", "SELECT fname FROM student WHERE age < 21"),
    ("wrong logic", "SELECT max(age) FROM student", "SELECT min(age) FROM student"),
    ("wrong logic",  # SQLite also takes a column name in single quotes
     "SELECT max(age) FROM student", "SELECT min(T1.'age') FROM student AS T1"),
    ("wrong logic",  # the same value, once in double and once in single quotes
     "SELECT fname FROM student WHERE sex = \"M\"", "SELECT fname FROM student WHERE sex != 'M'"),
    ("wrong logic",  # names defined by WITH are not tables of the database
     "SELECT max(age) FROM student", "WITH s AS (SELECT * FROM student) SELECT min(age) FROM s"),
]


@pytest.mark.parametrize(("category", "gold", "pred"), CASES)
def test_category(db, category, gold, pred):
    score = asdict(score_prediction(db, gold, pred))
    assert not score["correct"]
    assert categorise(db, gold, pred, score) == category


def test_every_category_is_tested():
    assert {c for c, _, _ in CASES} == set(CATEGORIES)


def test_a_correct_prediction_has_no_category(db):
    gold = "SELECT clubname FROM club"
    assert categorise(db, gold, gold, asdict(score_prediction(db, gold, gold))) is None

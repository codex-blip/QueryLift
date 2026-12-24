import dataclasses
import inspect
import itertools
import math
import random
from statistics import NormalDist

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from querylift.stats import Interval, _tail, accuracy, difference, kappa, share_of_wins


def scores(*databases):
    """One row per example; the databases are given as (correct, total)."""
    return [
        {"id": f"{db}-{i}", "db_id": f"db{db}", "correct": i < correct, "reason": "match" if i < correct else "values"}
        for db, (correct, total) in enumerate(databases) for i in range(total)
    ]


def paired_scores(*databases):
    """Two lists of rows; the databases are given as (correct in a, correct in b, total)."""
    return scores(*((a, total) for a, _, total in databases)), scores(*((b, total) for _, b, total in databases))


def random_scores(seed, databases=20):
    """Databases of unequal size with unequal accuracy, so that neighbouring bootstrap values differ."""
    rng = random.Random(seed)
    sizes = [rng.randint(1, 23) for _ in range(databases)]
    return paired_scores(*((rng.randint(0, size), rng.randint(0, size), size) for size in sizes))


def mirrored(interval):
    return Interval(-interval.estimate, -interval.high, -interval.low)


def test_interval_is_a_frozen_record():
    assert [f.name for f in dataclasses.fields(Interval)] == ["estimate", "low", "high"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        Interval(1.0, 0.0, 2.0).low = 1.0


@pytest.mark.parametrize("function", [accuracy, difference])
def test_defaults(function):
    parameters = inspect.signature(function).parameters
    assert parameters["seed"].default == 0
    assert parameters["n"].default == 10_000


# Estimates


@pytest.mark.parametrize("databases, estimate", [
    ([(3, 4)], 75), ([(1, 3)], 100 / 3), ([(5, 5), (2, 2)], 100), ([(0, 5), (0, 1)], 0), ([(1, 1), (0, 9)], 10),
    ([(1, 2), (2, 3), (4, 5)], 70), ([(50, 100), (0, 1), (1, 1)], 50),
], ids=["one database", "one third", "all correct", "none correct", "every example counts once", "three sizes",
        "one large database"])
def test_accuracy_estimate(databases, estimate):
    result = accuracy(scores(*databases), n=100)
    assert result.estimate == pytest.approx(estimate, abs=1e-9)
    assert all(isinstance(value, float) for value in dataclasses.astuple(result))
    assert 0 <= result.low <= result.high <= 100


@pytest.mark.parametrize("databases, estimate", [
    ([(3, 1, 4)], 50), ([(1, 3, 3)], -200 / 3), ([(5, 0, 5), (2, 0, 2)], 100), ([(1, 0, 1), (0, 3, 9)], -20),
    ([(2, 1, 2), (0, 1, 3)], 0), ([(7, 4, 10), (9, 9, 10), (0, 1, 5)], 8),
], ids=["better", "worse", "all against none", "every example counts once", "balanced", "three databases"])
def test_difference_estimate(databases, estimate):
    a, b = paired_scores(*databases)
    result = difference(a, b, n=100)
    assert result.estimate == pytest.approx(estimate, abs=1e-9)
    assert result.estimate == pytest.approx(accuracy(a, n=1).estimate - accuracy(b, n=1).estimate, abs=1e-9)
    assert all(isinstance(value, float) for value in dataclasses.astuple(result))
    assert -100 <= result.low <= result.high <= 100


def test_difference_pairs_rows_by_id():
    a = [{"id": i, "db_id": db, "correct": ok} for i, db, ok in [("1", "x", True), ("2", "x", True), ("3", "y", False)]]
    b = [{"id": i, "db_id": db, "correct": ok} for i, db, ok in [("3", "y", True), ("1", "x", False), ("2", "x", True)]]
    assert difference(a, b).estimate == pytest.approx(0)
    assert (difference(a, b).low, difference(a, b).high) == pytest.approx((-100, 50))


# Intervals


@pytest.mark.parametrize("correct, total", [(3, 7), (1, 3), (5, 11), (0, 4), (4, 4), (1, 1)])
def test_one_database_gives_no_width(correct, total):
    result = accuracy(scores((correct, total)), n=500)
    assert result.low == result.high == result.estimate
    a, b = paired_scores((correct, total // 2, total))
    result = difference(a, b, n=500)
    assert result.low == result.high == result.estimate


def tail(databases):
    """The share left out at each end, with the 97.5% points of Student's t from a printed table."""
    t = {5: 2.7764, 6: 2.5706, 10: 2.2622, 20: 2.0930, 30: 2.0452, 113: 1.9814}[databases]
    return NormalDist().cdf(-t * math.sqrt(databases / (databases - 1)))


@pytest.mark.parametrize("databases, error", [(5, 0.05), (6, 0.02), (10, 0.002), (20, 0.001), (30, 0.001), (113, 0.001)])
def test_share_left_out_at_each_end(databases, error):
    assert _tail(databases) == pytest.approx(tail(databases), rel=error)
    assert _tail(databases) < 0.025


def test_with_many_databases_the_share_is_the_usual_one():
    shares = [_tail(databases) for databases in (2, 3, 5, 20, 100, 1000, 100_000)]
    assert shares == sorted(shares)
    assert shares[-1] == pytest.approx(0.025, abs=1e-5)
    assert _tail(20) == pytest.approx(0.0159, abs=5e-5)  # the example in SPEC.md


@pytest.mark.parametrize("right, wrong, low, high", [(4, 4, 12.5, 87.5), (10, 10, 25, 75), (2, 8, 0, 50)],
                         ids=["4 of 8 databases", "10 of 20 databases", "2 of 10 databases"])
@pytest.mark.parametrize("size", [1, 6])
def test_whole_databases_are_drawn(right, wrong, low, high, size):
    """With all-or-nothing databases the bootstrap is binomial, so its ends are known: with 20 databases, 1.59% lies
    between P(at most 4 right) = 0.59% and P(at most 5 right) = 2.07%. Plain 2.5% would give 6 of 20, or 30%."""
    result = accuracy(scores(*[(size, size)] * right, *[(0, size)] * wrong))
    assert (result.low, result.high) == pytest.approx((low, high))


def exact_points(databases, value):
    """Points just around both ends of the interval, from all equally likely draws."""
    draws = sorted(value(draw) for draw in itertools.product(databases, repeat=len(databases)))
    share, noise = tail(len(databases)), 0.0015  # 10,000 random draws hit the share within +- 0.05 points (one sigma)
    return [draws[int(s * len(draws))] for s in (share - noise, share + noise, 1 - share - noise, 1 - share + noise)]


@pytest.mark.parametrize("databases", [
    [(20, 20), (1, 3), (0, 6), (2, 5), (5, 40), (3, 4)], [(9, 10), (1, 2), (0, 4), (3, 20), (6, 6), (7, 11)],
], ids=["large and poor", "large and mixed"])
def test_accuracy_with_unequal_databases(databases):
    points = exact_points(databases, lambda draw: 100 * sum(c for c, _ in draw) / sum(t for _, t in draw))
    result = accuracy(scores(*databases))
    assert points[0] - 1e-9 <= result.low <= points[1] + 1e-9
    assert points[2] - 1e-9 <= result.high <= points[3] + 1e-9


@pytest.mark.parametrize("databases", [
    [(20, 11, 20), (1, 2, 3), (0, 3, 6), (5, 1, 5), (10, 12, 40), (4, 2, 9)],
    [(9, 4, 10), (1, 2, 2), (0, 0, 4), (15, 9, 20), (2, 6, 6), (8, 7, 11)],
], ids=["large and level", "large and better"])
def test_difference_with_unequal_databases(databases):
    points = exact_points(databases, lambda draw: 100 * sum(a - b for a, b, _ in draw) / sum(t for *_, t in draw))
    result = difference(*paired_scores(*databases))
    assert points[0] - 1e-9 <= result.low <= points[1] + 1e-9
    assert points[2] - 1e-9 <= result.high <= points[3] + 1e-9


def test_difference_draws_the_same_databases_for_both():
    a, b = paired_scores(*[(10, 9, 10), (1, 0, 10), (12, 10, 20), (3, 0, 30)] * 4)
    for scored in (a, b):
        assert accuracy(scored, n=1000).high - accuracy(scored, n=1000).low > 20
    assert dataclasses.astuple(difference(a, b)) == pytest.approx((10, 10, 10))


def test_agreement_within_databases_widens_the_interval():
    clustered = accuracy(scores(*[(10, 10)] * 10, *[(0, 10)] * 10))
    mixed = accuracy(scores(*[(7, 10)] * 10, *[(3, 10)] * 10))
    spread = accuracy(scores(*[(5, 10)] * 20))
    assert clustered.estimate == mixed.estimate == spread.estimate == 50
    assert clustered.high - clustered.low > 30
    assert 1.5 * (mixed.high - mixed.low) < clustered.high - clustered.low
    assert (spread.low, spread.high) == pytest.approx((50, 50))
    assert mixed.high - mixed.low > 5


def simulated_databases(rng, chances):
    for db in range(25):
        chance = rng.choice(chances)
        yield from ((f"{db}-{i}", f"db{db}", chance) for i in range(rng.randint(5, 15)))


def test_accuracy_interval_covers_the_truth():
    covered = 0
    for simulation in range(150):
        rng = random.Random(simulation)
        rows = [{"id": i, "db_id": db, "correct": rng.random() < chance}
                for i, db, chance in simulated_databases(rng, [1.0, 0.2])]
        interval = accuracy(rows, seed=simulation, n=200)
        covered += interval.low <= 60 <= interval.high
    assert 0.85 <= covered / 150 < 1


def test_difference_interval_covers_the_truth():
    covered = 0
    for simulation in range(150):
        rng = random.Random(simulation)
        a, b = [], []
        for i, db, chance in simulated_databases(rng, [0.1, 0.5, 0.8]):
            a.append({"id": i, "db_id": db, "correct": rng.random() < chance + 0.1})
            b.append({"id": i, "db_id": db, "correct": rng.random() < chance})
        interval = difference(a, b, seed=simulation, n=200)
        covered += interval.low <= 10 <= interval.high
    assert 0.85 <= covered / 150 < 1


# Reproducibility


def test_same_seed_same_result():
    a, b = random_scores(1)
    random.seed(1)
    first = accuracy(a), difference(a, b)
    random.seed(2)
    assert (accuracy(a, seed=0, n=10_000), difference(a, b, 0, 10_000)) == first


def test_the_seed_changes_only_the_interval():
    a, b = random_scores(2)
    for results in ([accuracy(a, seed=seed, n=200) for seed in range(5)], [difference(a, b, seed, 200) for seed in range(5)]):
        assert len({r.estimate for r in results}) == 1
        assert len({(r.low, r.high) for r in results}) > 1


@pytest.mark.parametrize("order", ["reversed", "shuffled", "databases interleaved"])
def test_row_order_does_not_matter(order):
    a, b = random_scores(3)
    rng = random.Random(0)
    reorder = {
        "reversed": lambda rows: rows[::-1],
        "shuffled": lambda rows: rng.sample(rows, len(rows)),
        "databases interleaved": lambda rows: sorted(rows, key=lambda r: int(r["id"].split("-")[1])),
    }[order]
    assert accuracy(reorder(a), n=2000) == accuracy(a, n=2000)
    assert difference(reorder(a), reorder(b), n=2000) == difference(a, b, n=2000)
    assert difference(reorder(a), b, n=2000) == difference(a, b, n=2000)


@pytest.mark.parametrize("n", [1, 2, 3, 10, 39, 40, 41, 100, 199, 1000, 10_000])
def test_swapping_the_inputs_mirrors_the_interval(n):
    a, b = random_scores(n)
    assert difference(b, a, n=n) == mirrored(difference(a, b, n=n))


def test_difference_to_itself_is_zero():
    a, _ = random_scores(5)
    assert difference(a, a, n=1000) == difference(a, a[::-1], n=1000) == Interval(0, 0, 0)


rows_per_database = st.lists(
    st.integers(1, 9).flatmap(lambda total: st.tuples(st.integers(0, total), st.integers(0, total), st.just(total))),
    min_size=1, max_size=6,
)


@settings(max_examples=80, deadline=None, derandomize=True)
@given(databases=rows_per_database, seed=st.integers(0, 2**32), n=st.integers(1, 120))
def test_intervals_stay_within_the_range_of_the_databases(databases, seed, n):
    a, b = paired_scores(*databases)
    result = accuracy(a, seed, n)
    shares = [100 * correct / total for correct, _, total in databases]
    assert min(shares) - 1e-9 <= result.low <= result.high <= max(shares) + 1e-9
    result = difference(a, b, seed, n)
    gaps = [100 * (x - y) / total for x, y, total in databases]
    assert min(gaps) - 1e-9 <= result.low <= result.high <= max(gaps) + 1e-9
    assert difference(b, a, seed, n) == mirrored(result)


# Input that cannot be compared


def row(id_, db="x", correct=True):
    return {"id": id_, "db_id": db, "correct": correct}


@pytest.mark.parametrize("a, b", [
    ([], []),
    ([row("1")], []),
    ([row("1"), row("2")], [row("1")]),
    ([row("1"), row("2")], [row("1"), row("3")]),
    ([row("1"), row("1")], [row("1"), row("1")]),
    ([row("1"), row("1"), row("2")], [row("1"), row("2"), row("2")]),
    ([row("1"), row("1", correct=False)], [row("1")]),
    ([row("1", "x"), row("2", "y")], [row("1", "x"), row("2", "x")]),
    ([row("1", "x"), row("2", "y")], [row("1", "y"), row("2", "x")]),
], ids=["both empty", "one empty", "missing id", "other id", "same duplicate in both", "different duplicates",
        "duplicate in one", "other database", "databases swapped"])
def test_difference_refuses_lists_that_do_not_match(a, b):
    with pytest.raises(ValueError):
        difference(a, b)
    with pytest.raises(ValueError):
        difference(b, a)


def test_accuracy_refuses_an_empty_list():
    with pytest.raises(ValueError):
        accuracy([])


# Agreement between two readers


def test_kappa_worked_example():
    """Ten items; the readers agree on 4 + 2 + 1 = 7 of them, so the observed agreement is 0.7.

    Reader 1 uses a, b, c for 5, 4, 1 items and reader 2 for 5, 3, 2 items, so by chance they agree on
    0.5 * 0.5 + 0.4 * 0.3 + 0.1 * 0.2 = 0.39 of them, and kappa = (0.7 - 0.39) / (1 - 0.39) = 31 / 61.
    """
    pairs = [("a", "a")] * 4 + [("b", "b")] * 2 + [("c", "c"), ("a", "b"), ("b", "a"), ("b", "c")]
    assert kappa(pairs) == pytest.approx(31 / 61, abs=1e-12)


@pytest.mark.parametrize("counts, expected", [
    ({"aa": 20, "bb": 15, "ab": 5, "ba": 10}, 0.4), ({"aa": 3, "bb": 4}, 1), ({"aa": 7}, 1), ({"ab": 1, "ba": 1}, -1),
    ({"aa": 1, "ab": 1, "ba": 1, "bb": 1}, 0), ({"aa": 3, "ab": 2}, 0), ({"ab": 7}, 0), ({"aa": 90, "ab": 5, "ba": 5}, -1 / 19),
], ids=["moderate", "perfect", "always the same single label", "always opposite", "as by chance", "one reader never varies",
        "two different single labels", "high agreement, but all by chance"])
def test_kappa(counts, expected):
    pairs = [(first, second) for (first, second), count in counts.items() for _ in range(count)]
    assert kappa(pairs) == pytest.approx(expected, abs=1e-12)
    assert isinstance(kappa(pairs), float)


@settings(max_examples=100, deadline=None, derandomize=True)
@given(pairs=st.lists(st.tuples(st.sampled_from("abc"), st.sampled_from("abcd")), min_size=1, max_size=12))
def test_kappa_ignores_who_reads_first_the_order_and_the_names(pairs):
    value = pytest.approx(kappa(pairs), abs=1e-12)
    assert -1 - 1e-12 <= kappa(pairs) <= 1 + 1e-12
    assert (kappa(pairs) > 1 - 1e-12) == all(first == second for first, second in pairs)
    assert kappa([(second, first) for first, second in pairs]) == value
    assert kappa(sorted(pairs)) == kappa(pairs[::-1]) == value
    assert kappa([(f"error {first}", f"error {second}") for first, second in pairs]) == value


# How often a run would be the best one


def scores_of(correct_by_db):
    return [{"id": f"{db}-{i}", "db_id": db, "correct": c} for db, row in correct_by_db.items() for i, c in enumerate(row)]


def test_share_of_wins_worked_example():
    # Draws of two databases: x x (a wins), y y (b wins), x y and y x (both have 2 right: a tie).
    a, b = scores_of({"x": [1, 1], "y": [0, 0]}), scores_of({"x": [0, 0], "y": [1, 1]})
    wins = share_of_wins({"a": a, "b": b})
    assert wins["a"] == pytest.approx(50, abs=1.5) and sum(wins.values()) == pytest.approx(100)


def test_share_of_wins_depends_on_the_database_size():
    # b wins only when y is drawn twice (1 of 4 draws): with x and y together, a has 3 right and b has 2.
    a, b = scores_of({"x": [1, 1, 1], "y": [0, 0]}), scores_of({"x": [0, 0, 0], "y": [1, 1]})
    assert share_of_wins({"a": a, "b": b}) == {"a": pytest.approx(75, abs=1.5), "b": pytest.approx(25, abs=1.5)}


def test_a_run_that_is_always_better_always_wins():
    better, worse = scores_of({"x": [1, 1], "y": [1, 0]}), scores_of({"x": [1, 0], "y": [0, 0]})
    assert share_of_wins({"worse": worse, "better": better}) == {"worse": 0, "better": pytest.approx(100)}


def test_equal_runs_share_every_win():
    same = scores_of({"x": [1, 0], "y": [1, 1]})
    assert share_of_wins({"a": same, "b": same[::-1], "c": same}) == {n: pytest.approx(100 / 3) for n in "abc"}


@pytest.mark.parametrize("databases", [
    [(5, 0, 3, 5), (0, 4, 3, 6), (2, 2, 2, 4), (0, 1, 0, 1)], [(3, 3, 0, 3), (0, 0, 2, 9), (1, 0, 2, 2), (4, 4, 5, 7), (0, 1, 0, 1)],
], ids=["four databases", "five databases"])
def test_share_of_wins_agrees_with_all_possible_draws(databases):
    """A database is given as (correct in a, correct in b, correct in c, total)."""
    runs = {name: scores(*((db[k], db[-1]) for db in databases)) for k, name in enumerate("abc")}
    expected = dict.fromkeys(runs, 0)
    draws = list(itertools.product(databases, repeat=len(databases)))
    for draw in draws:
        right = {name: sum(db[k] for db in draw) for k, name in enumerate("abc")}
        best = [name for name in runs if right[name] == max(right.values())]
        for name in best:
            expected[name] += 100 / len(best) / len(draws)
    assert share_of_wins(runs) == pytest.approx(expected, abs=1.5)


def test_share_of_wins_does_not_depend_on_the_order():
    a, b = random_scores(4)
    wins = share_of_wins({"a": a, "b": b}, n=1000)
    assert 5 < wins["a"] < 95
    rng = random.Random(0)
    assert share_of_wins({"a": rng.sample(a, len(a)), "b": rng.sample(b, len(b))}, n=1000) == wins
    assert share_of_wins({"b": b, "a": a}, n=1000) == pytest.approx(wins)


@pytest.mark.parametrize("runs", [
    {}, {"a": scores_of({"x": [1, 1]}), "b": scores_of({"x": [1]})}, {"a": scores_of({"x": [1]}), "b": scores_of({"y": [1]})},
    {"a": scores_of({"x": [1]}) * 2}, {"a": [row("1", "x")], "b": [row("1", "x")], "c": [row("1", "y")]},
], ids=["no runs", "missing id", "other id", "duplicate id", "other database in the third run"])
def test_share_of_wins_refuses_runs_that_do_not_match(runs):
    with pytest.raises(ValueError):
        share_of_wins(runs)


def test_share_of_wins_refuses_empty_runs():
    with pytest.raises(ValueError):
        share_of_wins({"a": [], "b": []})

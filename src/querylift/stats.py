"""Confidence intervals that respect how the data was collected.

Questions about the same database succeed and fail together, so they are not independent. We therefore
resample whole databases, not single questions (a cluster bootstrap).
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.estimate:.1f} [{self.low:.1f}, {self.high:.1f}]"


def _tail(databases: int) -> float:
    """The share of draws to leave out at each end, so that the rest is a 95% interval.

    Plain bootstrap intervals leave out 2.5%, but are too narrow when there are few databases. We leave out less,
    for example 1.6% with 20 databases: the expanded percentile interval of Hesterberg (2015, arXiv 1411.5279).
    """
    if databases == 1:
        return 0.025  # all draws are equal, so any share gives the same interval
    z, df = NormalDist().inv_cdf(0.975), databases - 1
    # The 97.5% point of Student's t distribution as a series around z (Abramowitz and Stegun, 26.7.5)
    t = z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
    t += (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    return NormalDist().cdf(-t * math.sqrt(databases / df))


def _bootstrap(totals: dict[str, tuple[int, int]], seed: int, n: int) -> Interval:
    """`totals` maps a database to (sum of values, number of examples). The result is 100 * sum / examples."""
    if not totals:
        raise ValueError("no scores")
    groups = [totals[db] for db in sorted(totals)]
    rng = random.Random(seed)
    results = []
    for _ in range(n):
        drawn = rng.choices(groups, k=len(groups))
        results.append(100 * sum(value for value, _ in drawn) / sum(size for _, size in drawn))
    results.sort()
    cut = int(_tail(len(groups)) * n)
    estimate = 100 * sum(value for value, _ in groups) / sum(size for _, size in groups)
    return Interval(estimate, results[cut], results[n - 1 - cut])


def _by_id(scores: list[dict]) -> dict[str, dict]:
    rows = {s["id"]: s for s in scores}
    if len(rows) != len(scores):
        raise ValueError("an id occurs more than once")
    return rows


def accuracy(scores: list[dict], seed: int = 0, n: int = 10_000) -> Interval:
    totals = defaultdict(lambda: (0, 0))
    for s in _by_id(scores).values():
        right, size = totals[s["db_id"]]
        totals[s["db_id"]] = (right + bool(s["correct"]), size + 1)
    return _bootstrap(totals, seed, n)


def difference(a: list[dict], b: list[dict], seed: int = 0, n: int = 10_000) -> Interval:
    """Accuracy of `a` minus accuracy of `b` on the same examples, in percentage points."""
    a_rows, b_rows = _by_id(a), _by_id(b)
    if a_rows.keys() != b_rows.keys() or any(a_rows[i]["db_id"] != b_rows[i]["db_id"] for i in a_rows):
        raise ValueError("both runs must score exactly the same examples")
    totals = defaultdict(lambda: (0, 0))
    for i, row in a_rows.items():
        gain, size = totals[row["db_id"]]
        totals[row["db_id"]] = (gain + bool(row["correct"]) - bool(b_rows[i]["correct"]), size + 1)
    return _bootstrap(totals, seed, n)


def share_of_wins(runs: dict[str, list[dict]], seed: int = 0, n: int = 10_000) -> dict[str, float]:
    """How often each run would be the best one (in %) if other databases had been drawn. Ties are shared."""
    rows = {name: _by_id(scores) for name, scores in runs.items()}
    ids = {name: {i: s["db_id"] for i, s in by_id.items()} for name, by_id in rows.items()}
    if not rows or any(other != next(iter(ids.values())) for other in ids.values()):
        raise ValueError("all runs must score exactly the same examples")
    right = defaultdict(lambda: dict.fromkeys(rows, 0))  # database -> run -> correct answers
    for name, by_id in rows.items():
        for s in by_id.values():
            right[s["db_id"]][name] += bool(s["correct"])
    if not right:
        raise ValueError("no scores")
    groups = [right[db] for db in sorted(right)]
    rng = random.Random(seed)
    wins = dict.fromkeys(rows, 0.0)
    for _ in range(n):
        drawn = rng.choices(groups, k=len(groups))
        totals = {name: sum(g[name] for g in drawn) for name in rows}
        best = [name for name, total in totals.items() if total == max(totals.values())]
        for name in best:
            wins[name] += 100 / len(best) / n
    return wins


def kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa: how much more often two readers agree than by chance. 1 is perfect, 0 is chance."""
    n = len(pairs)
    agree = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    by_chance = sum(first[c] * second[c] for c in first) / n**2
    return (agree - by_chance) / (1 - by_chance) if by_chance < 1 else 1.0

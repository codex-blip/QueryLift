"""Run every distinct training gold query and record whether it works and how trustworthy it is.

Writes data/splits/gold_check.jsonl, identical on every run. See querylift/ambiguity.py for
`order_ambiguous`.
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from querylift.ambiguity import is_ambiguous, reordered_copies
from querylift.data import RAW, SPLITS, db_path
from querylift.executor import execute

WORKERS = 12
QUERIES_PER_JOB = 25  # splits the work of slow databases between workers


def check_queries(job: tuple[str, list[str]]) -> list[tuple[dict, float]]:
    db_id, queries = job
    db = db_path(db_id)
    out = []
    with tempfile.TemporaryDirectory(prefix="querylift_") as folder:
        copies = reordered_copies(db, Path(folder))
        for sql in queries:
            r = execute(db, sql)
            works = r.status == "ok" and not r.truncated
            out.append(({
                "db_id": db_id, "sql": sql, "status": "truncated" if r.truncated else r.status, "error": r.error,
                "n_rows": len(r.rows), "all_null": bool(r.rows) and all(v is None for row in r.rows for v in row),
                "order_ambiguous": is_ambiguous(db, copies, sql) if works else False,
            }, r.elapsed_ms))
    return out


def main() -> None:
    source_of = {}
    for name in ("train_spider.json", "train_others.json"):
        for ex in json.loads((RAW / name).read_text(encoding="utf-8")):
            source_of.setdefault((ex["db_id"], ex["query"]), name)
    by_db = defaultdict(list)
    for db_id, sql in source_of:
        by_db[db_id].append(sql)
    largest_first = sorted(by_db.items(), key=lambda kv: -db_path(kv[0]).stat().st_size)
    jobs = [(db, qs[i:i + QUERIES_PER_JOB]) for db, qs in largest_first for i in range(0, len(qs), QUERIES_PER_JOB)]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = {(r["db_id"], r["sql"]): (r, ms) for rs in pool.map(check_queries, jobs) for r, ms in rs}

    SPLITS.mkdir(parents=True, exist_ok=True)
    with (SPLITS / "gold_check.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for key in source_of:
            f.write(json.dumps(results[key][0]) + "\n")
    for name in ("train_spider.json", "train_others.json"):
        rs = [results[key] for key, source in source_of.items() if source == name]
        ok = [r for r, _ in rs if r["status"] == "ok"]
        print(f"{name}: {len(rs)} distinct queries, status {dict(Counter(r['status'] for r, _ in rs))}, "
              f"empty {sum(r['n_rows'] == 0 for r in ok)}, all-NULL {sum(r['all_null'] for r in ok)}, "
              f"ambiguous {dict(Counter(r['order_ambiguous'] for r in ok))}, "
              f"max rows {max(r['n_rows'] for r in ok)}, slowest {max(ms for _, ms in rs):.0f} ms")
    for r, _ in results.values():
        if r["status"] != "ok" or r["order_ambiguous"] is None:
            print(" ", r["db_id"], "|", r["status"], r["error"], "| ambiguous:", r["order_ambiguous"], "|", " ".join(r["sql"].split())[:150])


if __name__ == "__main__":
    main()

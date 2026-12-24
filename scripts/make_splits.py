"""Write the frozen splits. Run check_gold.py first. The output is identical on every run."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from querylift.data import RAW, SPLITS, db_path
from querylift.hardness import LEVELS, hardness
from querylift.splits import (
    MAX_VAL_FAMILY, choose_val_dbs, content_links, group_families, schema_links, text_values,
)

SEED = 42


def read_values(schema: dict) -> tuple[str, dict]:
    return schema["db_id"], text_values(db_path(schema["db_id"]), schema)


def load(name: str, gold: dict) -> tuple[list[dict], list[dict]]:
    good, dropped = [], []
    for i, ex in enumerate(json.loads((RAW / f"{name}.json").read_text(encoding="utf-8"))):
        check = gold[ex["db_id"], ex["query"]]
        if check["order_ambiguous"] is None:
            raise SystemExit(f"ambiguity was not decided for: {ex['query']}")
        row = {
            "id": f"{name}-{i:05d}", "db_id": ex["db_id"], "question": ex["question"].strip(),
            "gold_sql": ex["query"].strip(), "hardness": hardness(ex["sql"]),
            "gold_empty": check["n_rows"] == 0, "order_ambiguous": check["order_ambiguous"],
        }
        if check["status"] == "ok":
            good.append(row)
        else:
            dropped.append({"id": row["id"], "db_id": row["db_id"], "error": check["error"]})
    return good, dropped


def describe(rows: list[dict]) -> dict:
    levels = Counter(r["hardness"] for r in rows)
    return {
        "examples": len(rows), "databases": len({r["db_id"] for r in rows}),
        "distinct_sql": len({(r["db_id"], r["gold_sql"]) for r in rows}),
        "hardness_percent": {k: round(100 * levels[k] / len(rows), 1) for k in LEVELS},
        "gold_empty": sum(r["gold_empty"] for r in rows),
        "order_ambiguous": sum(r["order_ambiguous"] for r in rows),
    }


def main() -> None:
    gold = {}
    for line in (SPLITS / "gold_check.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        gold[r["db_id"], r["sql"]] = r
    spider, dropped = load("train_spider", gold)
    others, dropped_others = load("train_others", gold)
    schemas = json.loads((RAW / "tables_train.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(8) as pool:
        by_content = content_links(dict(pool.map(read_values, schemas)))
    links = {**schema_links(schemas), **by_content}
    families = group_families([s["db_id"] for s in schemas], links)
    spider_dbs = {r["db_id"] for r in spider}

    val_dbs, info = choose_val_dbs(spider, [s for s in schemas if s["db_id"] in spider_dbs], families, SEED)
    splits = {
        "train": [r for r in spider if r["db_id"] not in val_dbs],
        "val": [r for r in spider if r["db_id"] in val_dbs],
        "train_others": others,
    }
    for a, b in links:
        assert (a in val_dbs) == (b in val_dbs), f"related databases on both sides: {a}, {b}"
    too_big = {db for f in families if len(f) > MAX_VAL_FAMILY for db in f}
    per_db = Counter(r["db_id"] for r in splits["val"])

    def norm(r):
        return " ".join(r["question"].lower().replace("?", " ").replace(".", " ").split())

    train_questions = {norm(r) for r in splits["train"]}
    shared = sorted({norm(r) for r in splits["val"]} & train_questions)
    manifest = {
        "seed": SEED, "val_databases": sorted(val_dbs), "selection": info,
        "splits": {k: describe(v) for k, v in splits.items()},
        "val_examples_per_database": dict(per_db.most_common()),
        "val_effective_databases": round(len(splits["val"]) ** 2 / sum(n * n for n in per_db.values()), 1),
        "never_in_val": {"databases": len(too_big), "examples": sum(r["db_id"] in too_big for r in spider)},
        "families": [f for f in families if len(f) > 1],
        "content_links": [[a, b, why] for (a, b), why in sorted(by_content.items())],
        "dropped_broken_gold": dropped + dropped_others,
        "val_questions_also_in_train": shared, "sha256": {},
    }
    for name, rows in splits.items():
        blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        (SPLITS / f"{name}.jsonl").write_bytes(blob)
        manifest["sha256"][name] = hashlib.sha256(blob).hexdigest()
    (SPLITS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

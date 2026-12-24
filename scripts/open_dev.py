"""Step 6: take the Spider dev set out of the zip, check its gold queries, and write data/splits/dev.jsonl.

Works only after the plan of the final test is saved in data/splits/final_plan.json. Prints counts, never a question.
Dev databases that are related to a training database are listed in manifest_dev.json, found by the same rules that
kept related databases together in the validation split. No training question is changed.

python scripts/open_dev.py       # about 1 min
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from check_gold import QUERIES_PER_JOB, check_queries
from download_spider import PREFIX, SHA256, ZIP, sha256
from make_splits import describe, read_values

from querylift.data import FINAL_PLAN, RAW, SPLITS, db_path, load_split
from querylift.hardness import hardness
from querylift.runs import write_json, write_jsonl
from querylift.splits import content_links, group_families, schema_links

WORKERS = 8


def main() -> None:
    if not (SPLITS / FINAL_PLAN).exists():
        sys.exit(f"First write the plan of the final test to {SPLITS / FINAL_PLAN}. Dev stays closed until then.")
    if sha256(ZIP) != SHA256:
        sys.exit("the zip has changed")
    with zipfile.ZipFile(ZIP) as z:
        dev = json.loads(z.read(PREFIX + "dev.json"))
        dbs = sorted({ex["db_id"] for ex in dev})
        schemas = [t for t in json.loads(z.read(PREFIX + "tables.json")) if t["db_id"] in dbs]
        for db in dbs:
            db_path(db).parent.mkdir(parents=True, exist_ok=True)
            db_path(db).write_bytes(z.read(f"{PREFIX}database/{db}/{db}.sqlite"))

    by_db = defaultdict(dict)  # a dict keeps the order and drops repeats
    for ex in dev:
        by_db[ex["db_id"]][ex["query"]] = None
    jobs = [(db, list(qs)[i:i + QUERIES_PER_JOB]) for db, qs in by_db.items() for i in range(0, len(qs), QUERIES_PER_JOB)]
    train_schemas = json.loads((RAW / "tables_train.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(WORKERS) as pool:
        gold = {(r["db_id"], r["sql"]): r for rows in pool.map(check_queries, jobs) for r, _ in rows}
        links = {**schema_links(train_schemas + schemas), **content_links(dict(pool.map(read_values, train_schemas + schemas)))}

    rows, dropped = [], []
    for i, ex in enumerate(dev):
        check = gold[ex["db_id"], ex["query"]]
        if check["status"] != "ok":
            dropped.append({"id": f"dev-{i:05d}", "db_id": ex["db_id"], "error": check["error"]})
            continue
        if check["order_ambiguous"] is None:
            print("ambiguity was not decided, counted as ambiguous:", f"dev-{i:05d}")
        rows.append({
            "id": f"dev-{i:05d}", "db_id": ex["db_id"], "question": ex["question"].strip(), "gold_sql": ex["query"].strip(),
            "hardness": hardness(ex["sql"]), "gold_empty": check["n_rows"] == 0, "order_ambiguous": check["order_ambiguous"] is not False,
        })
    family = {db: f for f in group_families([s["db_id"] for s in train_schemas + schemas], links) for db in f}
    in_training = {e.db_id for e in load_split("train")}
    related = {db: [other for other in family[db] if other != db and other not in dbs] for db in dbs}

    def norm(question: str) -> str:
        return " ".join(question.lower().replace("?", " ").replace(".", " ").split())

    train_questions = {norm(e.question) for e in load_split("train")}
    waiting = SPLITS / "dev.jsonl.waiting"  # gets its real name last, because this name opens dev
    write_jsonl(waiting, rows)
    manifest = {
        "sha256": {"dev": hashlib.sha256(waiting.read_bytes()).hexdigest()},
        "plan_sha256": hashlib.sha256((SPLITS / FINAL_PLAN).read_bytes()).hexdigest(),
        "split": describe(rows), "examples_per_database": dict(Counter(r["db_id"] for r in rows).most_common()),
        "related_databases": {db: others for db, others in related.items() if others},
        "related_databases_in_train": sorted(db for db, others in related.items() if in_training & set(others)),
        "links": [[a, b, why] for (a, b), why in sorted(links.items()) if (a in dbs) != (b in dbs)],
        "questions_also_in_train": sum(norm(r["question"]) in train_questions for r in rows),
        "dropped_broken_gold": dropped,
    }
    write_json(SPLITS / "manifest_dev.json", manifest)
    waiting.replace(SPLITS / "dev.jsonl")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

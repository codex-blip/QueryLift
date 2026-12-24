"""Find the database and the tables for a question when nobody says which database it is about.

The pool is all 140 databases of train and val, for dev questions also the 20 of dev. Every table is one text, with or without example values. A database is
as good as its best table. The gold query is used only here, to measure.

python scripts/retrieve_tables.py --split train --sample 600     # to choose a method
python scripts/retrieve_tables.py --split val
"""
from __future__ import annotations

import argparse
import numpy as np

from querylift.data import ROOT, db_path, load_split
from querylift.retrieval import BM25, fuse, ranking, table_text, used_tables
from querylift.runs import write_json
from querylift.schema import example_values, read_schema

RERANKED = 30
DATABASES = 5


def rank_databases(order: list[int], owner: list[str]) -> list[str]:
    """By the best table of each database. Adding up several tables was worse: it favours large databases."""
    return list(dict.fromkeys(owner[i] for i in order))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample", type=int)
    args = parser.parse_args()
    from querylift.embed import QUERY_START, Embedder, Reranker

    databases = sorted({e.db_id for split in {"train", "val", args.split} for e in load_split(split)})
    tables = [(db, t) for db in databases for t in read_schema(db_path(db))]
    owner, name = [db for db, _ in tables], [t.name.lower() for _, t in tables]
    texts = {"plain": [table_text(db, t) for db, t in tables],
             "values": [table_text(db, t, example_values(db_path(db), t)) for db, t in tables]}
    examples = load_split(args.split, args.sample)
    questions = [e.question for e in examples]

    embedder = Embedder()
    vectors = embedder.encode([QUERY_START + q for q in questions])
    orders = {}
    for text, documents in texts.items():
        keyword = BM25(documents)
        orders[f"bm25_{text}"] = a = [ranking(keyword.scores(q)) for q in questions]
        orders[f"embed_{text}"] = b = [ranking(row) for row in vectors @ embedder.encode(documents).T]
        orders[f"hybrid_{text}"] = [fuse([x, y]) for x, y in zip(a, b)]
    del embedder
    reranker = Reranker()
    for text, documents in texts.items():
        methods = [f"{m}_{text}" for m in ("bm25", "embed", "hybrid")]
        pairs = sorted({(q, i) for m in methods for q, order in enumerate(orders[m]) for i in order[:RERANKED]})
        score = dict(zip(pairs, reranker.scores([(questions[q], documents[i]) for q, i in pairs]).tolist()))
        for m in methods:
            orders[f"{m}_rerank"] = [
                sorted(o[:RERANKED], key=lambda i: -score[q, i]) + o[RERANKED:] for q, o in enumerate(orders[m])
            ]

    gold = [used_tables(e.gold_sql) for e in examples]
    if not all(g <= {name[i] for i in range(len(tables)) if owner[i] == e.db_id} for e, g in zip(examples, gold)):
        raise SystemExit("a gold query uses a table that its database does not have")
    saved = {}
    percent = lambda hits: f"{100 * np.mean(list(hits)):.1f}"
    print(f"{len(examples)} questions, {len(databases)} databases, {len(tables)} tables\n")
    print("| method | right database first | among 3 | among 5 | all gold tables among the best 5 of the pool | 10 | 20 "
          "| among the best 3 of the right database | 5 | 8 |\n|---|---|---|---|---|---|---|---|---|---|")
    for method, rankings in orders.items():
        ranked = [rank_databases(o, owner) for o in rankings]
        own = [[name[i] for i in o if owner[i] == e.db_id] for e, o in zip(examples, rankings)]
        cells = [percent(e.db_id in r[:k] for e, r in zip(examples, ranked)) for k in (1, 3, 5)]
        cells += [percent(g <= {name[i] for i in o[:k] if owner[i] == e.db_id} for e, g, o in zip(examples, gold, rankings)) for k in (5, 10, 20)]
        cells += [percent(g <= set(o[:k]) for g, o in zip(gold, own)) for k in (3, 5, 8)]
        print(f"| {method} | " + " | ".join(cells) + " |")
        saved[method] = {e.id: {"databases": r[:DATABASES], "tables": o} for e, r, o in zip(examples, ranked, own)}
    folder = ROOT / "data" / "retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / (f"tables_{args.split}" + (f"_{args.sample}" if args.sample else "") + ".json"), saved)


if __name__ == "__main__":
    main()

"""Rank the train examples for every question with each search method, save the best ones and measure them.

A good example has the same SQL structure as the gold query of the question (names and constants masked). The gold
query is used only here, to measure. It never influences a ranking. For train questions, examples from the same
family of databases are left out, as for val.

python scripts/retrieve_examples.py --split train --sample 600     # to choose a method
python scripts/retrieve_examples.py --split val --draft val_ddl_inline

--draft names a finished run without examples. The method `draft` then looks for examples whose structure is similar to
the SQL that the model wrote there, so it needs a first answer to every question.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from querylift.data import ROOT, db_path, load_split
from querylift.retrieval import BM25, fuse, load_pool, mask_question, ranking, similarity, skeleton
from querylift.runs import read_jsonl, write_json
from querylift.schema import read_schema

KEPT, CANDIDATES, RERANKED = 10, 50, 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--draft", help="folder name inside runs/")
    args = parser.parse_args()
    from querylift.embed import Embedder, Reranker

    pool = load_pool()
    questions = load_split(args.split, args.sample)
    asked = {"plain": [e.question for e in questions]}
    stored = {"plain": [e.question for e in pool.examples]}
    schemas = {db: read_schema(db_path(db)) for db in {e.db_id for e in (*questions, *pool.examples)}}
    for texts, examples in ((asked, questions), (stored, pool.examples)):
        texts["masked"] = [mask_question(e.question, schemas[e.db_id]) for e in examples]
    structures = [skeleton(e.gold_sql) for e in pool.examples]

    seconds: dict[str, float] = {}
    orders: dict[str, list[list[int]]] = {"random": [pool.random_order(e.db_id, e.question) for e in questions]}

    def allowed_only(rankings: list[list[int]]) -> list[list[int]]:
        """Only examples that may be shown, and only one per SQL query, so that every method fills its places alike."""
        return [pool.pick(order, e.db_id, CANDIDATES) for order, e in zip(rankings, questions)]

    embedder = Embedder()
    for text in ("plain", "masked"):
        index = BM25(stored[text])
        start = time.perf_counter()
        orders[f"bm25_{text}"] = allowed_only([ranking(index.scores(q)) for q in asked[text]])
        seconds[f"bm25_{text}"] = time.perf_counter() - start
        vectors = embedder.encode(stored[text])
        start = time.perf_counter()
        orders[f"embed_{text}"] = allowed_only([ranking(s) for s in embedder.encode(asked[text]) @ vectors.T])
        seconds[f"embed_{text}"] = time.perf_counter() - start
        both = zip(orders[f"bm25_{text}"], orders[f"embed_{text}"])
        orders[f"hybrid_{text}"] = allowed_only([fuse(list(pair)) for pair in both])
    del embedder

    if args.draft:
        drafts = {p["id"]: p["pred_sql"] or "" for p in read_jsonl(ROOT / "runs" / args.draft / "predictions.jsonl")}
        distinct = sorted(set(structures))
        orders["draft"] = []
        start = time.perf_counter()
        for e, similar in zip(questions, orders["embed_masked"]):
            near = {s: similarity(skeleton(drafts[e.id]), s) for s in distinct}
            place = {i: rank for rank, i in enumerate(similar)}  # equal structures: the more similar question first
            order = sorted(range(len(structures)), key=lambda i: (-near[structures[i]], place.get(i, len(place)), i))
            orders["draft"].append(pool.pick(order, e.db_id, CANDIDATES))
        seconds["draft"] = time.perf_counter() - start

    reranker = Reranker()
    for text in ("plain", "masked"):
        methods = [f"{method}_{text}" for method in ("bm25", "embed", "hybrid")]
        # Each pair is scored once, even if several methods found it.
        found = [sorted({i for m in methods for i in orders[m][q][:RERANKED]}) for q in range(len(questions))]
        pairs = [(q, i) for q, order in enumerate(found) for i in order]
        start = time.perf_counter()
        score = dict(zip(pairs, reranker.scores([(asked[text][q], stored[text][i]) for q, i in pairs]).tolist()))
        per_pair = (time.perf_counter() - start) / len(pairs)
        for m in methods:
            orders[f"{m}_rerank"] = [
                sorted(order[:RERANKED], key=lambda i: -score[q, i]) for q, order in enumerate(orders[m])
            ]
            seconds[f"{m}_rerank"] = per_pair * RERANKED * len(questions)

    kept = {name: [pool.pick(order, e.db_id, KEPT) for order, e in zip(rankings, questions)] for name, rankings in orders.items()}
    name = f"examples_{args.split}" + (f"_{args.sample}" if args.sample else "")
    folder = ROOT / "data" / "retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"{name}.json", {
        method: {e.id: [pool.examples[i].id for i in order] for e, order in zip(questions, rankings)} for method, rankings in kept.items()
    })

    wanted = [skeleton(e.gold_sql) for e in questions]
    possible = np.mean([any(structures[i] == w for i in pool.allowed(e.db_id)) for e, w in zip(questions, wanted)])
    print(f"{len(questions)} questions; {100 * possible:.1f}% have an allowed example with the same structure\n")
    print("| method | same structure among the best 1 | 3 | 5 | 10 | mean similarity of the best 5 | ms per question |\n|---|---|---|---|---|---|---|")
    for method, rankings in kept.items():
        hits = [100 * np.mean([w in {structures[i] for i in order[:k]} for w, order in zip(wanted, rankings)]) for k in (1, 3, 5, 10)]
        near = np.mean([np.mean([similarity(w, structures[i]) for i in order[:5]]) for w, order in zip(wanted, rankings)])
        ms = f"{1000 * seconds[method] / len(questions):.1f}" if method in seconds else ""
        print(f"| {method} | " + " | ".join(f"{h:.1f}" for h in hits) + f" | {near:.3f} | {ms} |")


if __name__ == "__main__":
    main()

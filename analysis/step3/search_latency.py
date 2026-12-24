"""Search time for one question at a time, as in the demo: find 3 examples among 5,971, and rank the tables of one database.

python analysis/step3/search_latency.py        # 200 val questions, under a minute; needs the two small models
"""
import time
from statistics import median

import numpy as np

from querylift.data import db_path, load_split
from querylift.embed import DEVICE, QUERY_START, Embedder, Reranker
from querylift.retrieval import BM25, fuse, load_pool, mask_question, ranking, table_text
from querylift.schema import example_values, read_schema

pool, questions = load_pool(), load_split("val", 200)
schemas = {db: read_schema(db_path(db)) for db in {e.db_id for e in (*questions, *pool.examples)}}
stored = [mask_question(e.question, schemas[e.db_id]) for e in pool.examples]
embedder, reranker = Embedder(), Reranker()
keyword, vectors = BM25(stored), embedder.encode(stored)
tables = {}
for db in {e.db_id for e in questions}:
    texts = [table_text(db, t, example_values(db_path(db), t)) for t in schemas[db]]
    tables[db] = BM25(texts), embedder.encode(texts)
times: dict[str, list[float]] = {"examples, keyword": [], "examples, embedding": [], "re-ranking 30 examples": [], "tables, hybrid": []}
for n, e in enumerate([*questions[:5], *questions]):  # the first five only warm up
    marks = [time.perf_counter()]
    pool.pick(ranking(keyword.scores(mask_question(e.question, schemas[e.db_id]))), e.db_id, 3)
    marks.append(time.perf_counter())
    masked = mask_question(e.question, schemas[e.db_id])
    near = pool.pick(ranking(embedder.encode([masked])[0] @ vectors.T), e.db_id, 30)
    marks.append(time.perf_counter())
    reranker.scores([(masked, stored[i]) for i in near])
    marks.append(time.perf_counter())
    index, table_vectors = tables[e.db_id]
    fuse([ranking(index.scores(e.question)), ranking(embedder.encode([QUERY_START + e.question])[0] @ table_vectors.T)])
    marks.append(time.perf_counter())
    if n >= 5:
        for name, a, b in zip(times, marks, marks[1:]):
            times[name].append(1000 * (b - a))
print(f"{len(questions)} questions, one at a time, small models on {DEVICE}")
for name, ms in times.items():
    print(f"{name}: median {median(ms):.1f} ms, 95% below {np.quantile(ms, .95):.1f} ms")

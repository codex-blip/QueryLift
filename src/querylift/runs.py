"""Save every prediction of a run and score it.

A run is a folder: config.json, predictions.jsonl (written by the model side), then scores.jsonl and
summary.json (written here). Each prediction is {"id", "pred_sql", "gen_ms"} plus any extra fields.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .data import SPLITS, Example, db_path, load_split
from .evaluator import score_prediction
from .hardness import LEVELS

INVALID = ("error", "forbidden", "empty_query")  # SQLite refused it; timeouts are reported separately


def _write(path: Path, text: str) -> None:
    """All or nothing: an interruption never leaves half a file under the final name."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def write_json(path: Path, data: dict) -> None:
    _write(path, json.dumps(data, indent=2) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    _write(path, "".join(json.dumps(row) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_predictions(predictions: list[dict]) -> None:
    """One malformed row must fail here, not halfway through scoring."""
    for p in predictions:
        if not isinstance(p.get("id"), str) or "pred_sql" not in p or not isinstance(p["pred_sql"], str | None):
            raise ValueError(f"a prediction needs a text id, and pred_sql as text or null: {p}")
        if not isinstance(p.get("gen_ms"), int | float | None):
            raise ValueError(f"gen_ms must be a number or null: {p}")


def save_predictions(run_dir: Path, config: dict, predictions: Iterable[dict]) -> None:
    if (run_dir / "predictions.jsonl").exists():
        raise FileExistsError(f"{run_dir} already has predictions; use a new run name")
    predictions = list(predictions)
    check_predictions(predictions)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)
    write_jsonl(run_dir / "predictions.jsonl", predictions)


def _score(job: tuple[Example, dict]) -> dict:
    example, prediction = job
    score = score_prediction(db_path(example.db_id), example.gold_sql, prediction["pred_sql"])
    return {"id": example.id, "db_id": example.db_id, "hardness": example.hardness, **asdict(score)}


def _percent(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 2) if whole else None


def _latency(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {"n": len(ordered), "median_ms": round(median(ordered), 2), "p95_ms": round(p95, 2)}


def summarise(scores: list[dict], predictions: list[dict], examples: list[Example]) -> dict:
    n = len(scores)

    def accuracy(rows: list[dict]) -> dict:
        right = sum(r["correct"] for r in rows)
        return {"correct": right, "n": len(rows), "percent": _percent(right, len(rows))}

    ambiguous = {e.id for e in examples if e.order_ambiguous}
    per_db = {db: accuracy([r for r in scores if r["db_id"] == db]) for db in sorted({r["db_id"] for r in scores})}
    statuses = Counter(r["pred_status"] for r in scores)
    return {
        "execution_accuracy": accuracy(scores),
        "invalid_sql_percent": _percent(sum(statuses[s] for s in INVALID), n),
        "timeout_percent": _percent(statuses["timeout"], n),
        "by_hardness": {h: accuracy([r for r in scores if r["hardness"] == h]) for h in LEVELS},
        "gold_not_empty": accuracy([r for r in scores if not r["gold_empty"]]),
        "gold_not_ambiguous": accuracy([r for r in scores if r["id"] not in ambiguous]),
        "statuses": dict(statuses),
        "reasons": dict(Counter(r["reason"] for r in scores).most_common()),
        "generation_latency": _latency([p["gen_ms"] for p in predictions if p.get("gen_ms") is not None]),
        "execution_latency": _latency([r["exec_ms"] for r in scores if r["pred_status"] in ("ok", "timeout")]),
        "per_database": per_db,
    }


def evaluate_run(run_dir: Path, split: str, workers: int = 4, sample: int | None = None) -> dict:
    examples = load_split(split, sample)
    split_hash = hashlib.sha256((SPLITS / f"{split}.jsonl").read_bytes()).hexdigest()
    manifest = json.loads((SPLITS / ("manifest_dev.json" if split == "dev" else "manifest.json")).read_text(encoding="utf-8"))
    if split_hash != manifest["sha256"][split]:
        raise ValueError(f"{split}.jsonl does not match the manifest; run make_splits.py again")
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    check_predictions(predictions)
    by_id = {p["id"]: p for p in predictions}
    expected = {e.id for e in examples}
    if len(by_id) != len(predictions) or by_id.keys() != expected:
        raise ValueError(
            f"predictions must cover every {split} example exactly once: {len(predictions)} rows, "
            f"{len(by_id)} distinct ids, {len(expected - by_id.keys())} missing, "
            f"{len(by_id.keys() - expected)} unknown"
        )
    jobs = [(e, by_id[e.id]) for e in examples]
    with ProcessPoolExecutor(workers) as pool:
        scores = list(pool.map(_score, jobs, chunksize=16))
    summary = summarise(scores, predictions, examples)
    summary = {"split": split, "split_sha256": split_hash, **summary}
    write_jsonl(run_dir / "scores.jsonl", scores)
    write_json(run_dir / "summary.json", summary)
    return summary

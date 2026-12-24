"""Load the frozen splits. The Spider dev set can only be loaded after the plan of the final test is saved (step 6)."""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("QUERYLIFT_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw" / "spider"
SPLITS = ROOT / "data" / "splits"
SPLIT_NAMES = ("train", "val", "train_others", "dev")
FINAL_PLAN = "final_plan.json"  # which variants the final test compares, written before dev was opened


class FinalTestLocked(RuntimeError):
    """Raised on any attempt to read the final test set before its plan is saved."""


@dataclass(frozen=True)
class Example:
    id: str
    db_id: str
    question: str
    gold_sql: str
    hardness: str
    gold_empty: bool  # the gold query returns no rows, so a wrong query can match by luck
    order_ambiguous: bool  # SQL allows more than one correct answer (ties)


def load_split(name: str, sample: int | None = None) -> list[Example]:
    """`sample` gives that many random examples of the split, the same ones every time."""
    if name == "test" or (name == "dev" and not (all((SPLITS / f).exists() for f in (FINAL_PLAN, "manifest_dev.json", "dev.jsonl")))):
        raise FinalTestLocked("The Spider dev set is the final test. scripts/open_dev.py opens it, after the plan is saved.")
    if name == "dev":
        opened_with = json.loads((SPLITS / "manifest_dev.json").read_text(encoding="utf-8"))["plan_sha256"]
        if hashlib.sha256((SPLITS / FINAL_PLAN).read_bytes()).hexdigest() != opened_with:
            raise FinalTestLocked("The plan of the final test was changed after dev was opened.")
    if name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}; choose from {SPLIT_NAMES}")
    with (SPLITS / f"{name}.jsonl").open(encoding="utf-8") as f:
        examples = [Example(**json.loads(line)) for line in f]
    return examples if sample is None else random.Random(0).sample(examples, sample)


def db_path(db_id: str) -> Path:
    return RAW / "database" / db_id / f"{db_id}.sqlite"

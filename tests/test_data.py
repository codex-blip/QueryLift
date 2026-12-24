"""Checks on the real Spider files. Skipped when the data has not been downloaded."""
import hashlib
import json
import sys
from collections import Counter

import pytest

from querylift.data import RAW, ROOT, SPLITS, db_path, load_split
from querylift.hardness import hardness
from querylift.splits import schema_links

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (SPLITS / "manifest.json").exists(), reason="run the data scripts first"),
]


needs_databases = pytest.mark.skipif(not (RAW / "database").exists(), reason="run the data scripts first")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def splits():
    return {name: load_split(name) for name in ("train", "val", "train_others")}


def test_files_match_the_manifest(manifest):
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((SPLITS / f"{name}.jsonl").read_bytes()).hexdigest() == expected


@needs_databases
def test_no_database_or_related_database_crosses_the_split(splits, manifest):
    dbs = {name: {e.db_id for e in rows} for name, rows in splits.items()}
    val = dbs["val"]
    assert not val & (dbs["train"] | dbs["train_others"])
    schemas = json.loads((RAW / "tables_train.json").read_text(encoding="utf-8"))
    for a, b in list(schema_links(schemas)) + [(a, b) for a, b, _ in manifest["content_links"]]:
        assert (a in val) == (b in val), (a, b)


@pytest.mark.parametrize("a, b", [
    ("chinook_1", "store_1"), ("insurance_and_eClaims", "insurance_policies"),
    ("insurance_and_eClaims", "insurance_fnol"), ("station_weather", "train_station"),
])
def test_known_copies_are_recognised_as_one_family(manifest, a, b):
    assert any({a, b} <= set(f) for f in manifest["families"])


def test_no_family_dominates_validation(splits, manifest):
    counts = Counter(e.db_id for e in splits["val"])
    families = manifest["families"] + [[db] for db in counts]
    assert max(sum(counts[db] for db in f) for f in families) <= 0.10 * len(splits["val"])


@needs_databases
def test_every_example_is_accounted_for(splits, manifest):
    ids = [e.id for rows in splits.values() for e in rows]
    assert len(ids) == len(set(ids))
    assert len(ids) + len(manifest["dropped_broken_gold"]) == 7000 + 1659
    assert all(db_path(e.db_id).is_file() for rows in splits.values() for e in rows)


@needs_databases
def test_dev_databases_exist_only_after_dev_was_opened(splits):
    assert {p.name for p in RAW.iterdir()} == {
        "README.txt", "database", "tables_train.json", "train_others.json", "train_spider.json"
    }
    used = {e.db_id for rows in splits.values() for e in rows}
    dev = {e.db_id for e in load_split("dev")} if (SPLITS / "dev.jsonl").exists() else set()
    assert not used & dev
    assert {p.name for p in (RAW / "database").iterdir()} == used | dev


@needs_databases
def test_hardness_matches_the_official_code():
    official_dir = str(ROOT / "third_party" / "test_suite_sql_eval")
    sys.path.insert(0, official_dir)
    try:
        from evaluation import Evaluator
    finally:
        sys.path.remove(official_dir)
    official = Evaluator()
    for name in ("train_spider.json", "train_others.json"):
        for ex in json.loads((RAW / name).read_text(encoding="utf-8")):
            assert hardness(ex["sql"]) == official.eval_hardness(ex["sql"]), ex["query"]

"""Download Spider from the official link, verify it, and extract ONLY the training side.

dev.json, dev_gold.sql and the 20 dev databases stay inside the zip until step 6.
Licence: CC BY-SA 4.0 (https://yale-lily.github.io/spider).
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "raw" / "spider_zip" / "spider_data.zip"
OUT = ROOT / "data" / "raw" / "spider"
DRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
PREFIX = "spider_data/"
TRAIN_FILES = ["train_spider.json", "train_others.json", "README.txt"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not ZIP.exists():
        import gdown

        ZIP.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=DRIVE_ID, output=str(ZIP))
    got = sha256(ZIP)
    if got != SHA256:
        sys.exit(f"checksum mismatch: expected {SHA256}, got {got}. The upstream file changed; do not mix results.")

    with zipfile.ZipFile(ZIP) as z:
        train = [ex for name in TRAIN_FILES[:2] for ex in json.loads(z.read(PREFIX + name))]
        train_dbs = {ex["db_id"] for ex in train}
        dev = json.loads(z.read(PREFIX + "dev.json"))
        dev_dbs = {ex["db_id"] for ex in dev}  # only ids and a count are used
        assert not train_dbs & dev_dbs, "a database is in both train and dev"

        OUT.mkdir(parents=True, exist_ok=True)
        for name in TRAIN_FILES:
            (OUT / name).write_bytes(z.read(PREFIX + name))
        tables = [t for t in json.loads(z.read(PREFIX + "tables.json")) if t["db_id"] in train_dbs]
        (OUT / "tables_train.json").write_text(json.dumps(tables), encoding="utf-8")

        names = set(z.namelist())
        written = 0
        for db in sorted(train_dbs):
            member = f"{PREFIX}database/{db}/{db}.sqlite"
            assert member in names, f"missing database {db}"
            target = OUT / "database" / db / f"{db}.sqlite"
            data = z.read(member)
            if not target.exists() or target.stat().st_size != len(data):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            written += 1
    print(f"train examples {len(train)}, train databases {written}, schemas {len(tables)}")
    print(f"dev kept in the zip: {len(dev)} examples, {len(dev_dbs)} databases, overlap with train: 0")


if __name__ == "__main__":
    main()

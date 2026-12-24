"""How many invalid answers use a name that exists in the solved examples of their prompt, but not in the database?

python analysis/step3/copied_names.py train_600_rag_random_5 train_600_rag_embed_masked_5
Last columns: the same count for the baseline's answers, with the same examples. The baseline never saw them,
so this is how often a name matches by chance.
"""
import json
import re
import sys

from querylift.data import ROOT, db_path, load_split
from querylift.retrieval import hide_names
from querylift.runs import read_jsonl
from querylift.schema import read_schema


def missing_name(score: dict) -> str | None:
    found = re.match(r"no such (?:column|table): (.+?)(?: - should this be.*)?$", score["pred_error"] or "")
    return found.group(1).replace('"', "").lower().rpartition(".")[2] if found else None


def names_in(db_id: str) -> set[str]:
    tables = read_schema(db_path(db_id))
    return {t.name.lower() for t in tables} | {c.name.lower() for t in tables for c in t.columns}


solved = {e.id: e.gold_sql for e in load_split("train")}
baseline = None
print("| run | invalid | name not in the database | of these, in the examples | baseline: name not in the database | in the same examples |")
print("|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    folder = ROOT / "runs" / run
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config = config.get("settings", config) | config
    start = config["split"] + (f"_{config['sample']}" if config["sample"] else "")
    ranked = json.loads((ROOT / "data" / "retrieval" / f"examples_{start}.json").read_text(encoding="utf-8"))[config["examples"]]
    counts = []
    for name in (run, f"{start}_ddl_inline"):
        invalid = new = copied = 0
        for s in read_jsonl(ROOT / "runs" / name / "scores.jsonl"):
            if s["pred_status"] == "ok":
                continue
            invalid += 1
            missing = missing_name(s)
            if missing is None or missing in names_in(s["db_id"]):
                continue
            new += 1
            shown = hide_names if config.get("style") == "hidden" else str
            seen = " ".join(shown(solved[i]) for i in ranked[s["id"]][:config["k"]]).lower()
            copied += missing in set(re.findall(r"\w+", seen))
        counts += [invalid, new, copied]
    print(f"| {run} | {counts[0]} | {counts[1]} | {counts[2]} | {counts[4]} | {counts[5]} |")

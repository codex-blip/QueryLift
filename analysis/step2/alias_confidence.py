"""How sure is the model when it writes the first alias number (the 2 in `SELECT T2.name`)?

The SELECT list comes before FROM, where the aliases get their meaning. If a wrong alias is a guess, the
model should give its number a lower probability than in answers that turned out right.

python analysis/step2/alias_confidence.py val_ddl_inline
"""
from __future__ import annotations

import argparse
import json
import re
from statistics import median, quantiles

import torch

from querylift.data import ROOT, db_path, load_split
from querylift.errors import categorise
from querylift.model import Generator
from querylift.prompts import build_prompt
from querylift.runs import read_jsonl


@torch.inference_mode()
def probabilities(generator: Generator, prompt: str, sql: str, position: int) -> tuple[float, float]:
    """The probability of the digit at `position` in the SQL, and of the most likely other digit."""
    before = generator.texts([prompt])[0] + sql[len("SELECT"):position]
    ids = generator.tokenizer(before, return_tensors="pt").input_ids.to("cuda")
    p = generator.model(ids, logits_to_keep=1).logits[0, -1].float().softmax(-1)
    digits = {d: p[generator.tokenizer.convert_tokens_to_ids(d)].item() for d in "123456789"}
    written = digits.pop(sql[position])
    return written, max(digits.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder name inside runs/")
    run = ROOT / "runs" / parser.parse_args().run
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    examples = {e.id: e for e in load_split(config["split"], config["sample"])}
    predictions = {p["id"]: p["pred_sql"] for p in read_jsonl(run / "predictions.jsonl")}
    generator = Generator()
    groups: dict[str, list[tuple[float, float]]] = {"right answers": [], "wrong alias in the SELECT list": []}
    for s in read_jsonl(run / "scores.jsonl"):
        e, sql = examples[s["id"]], predictions[s["id"]]
        alias = re.match(r"SELECT\s[^()]*?\bT(\d)\.\w+", sql)
        if not alias or alias.end() > re.search(r"\bFROM\b", sql).start():
            continue  # no alias before FROM, or not right at the beginning
        if s["correct"]:
            group = "right answers"
        elif categorise(db_path(e.db_id), e.gold_sql, sql, s) == "wrong alias" and s["pred_error"].endswith(f": {alias[0].split()[-1]}"):
            group = "wrong alias in the SELECT list"
        else:
            continue
        prompt = build_prompt(config["format"], db_path(e.db_id), e.question, config["rules"])
        groups[group].append(probabilities(generator, prompt, sql, alias.start(1)))
    print(f"{run.name}: probability of the alias number that the model wrote, and of the best other number")
    for group, values in groups.items():
        written, other = zip(*values)
        low, _, high = quantiles(written, n=4)
        print(f"{group}: n = {len(values)}, written: median {median(written):.2f}, middle half {low:.2f} to {high:.2f}; "
              f"other: median {median(other):.2f}")

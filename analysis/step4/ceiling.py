"""For how many questions is at least one candidate right, and why does the vote miss them?

python analysis/step4/ceiling.py train_600_vote_prompts9_t0.5_repair
"""
import json
import sys
from collections import Counter

from querylift.correct import repair
from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.runs import read_jsonl

for run in sys.argv[1:]:
    config = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))
    voted = {s["id"]: s for s in read_jsonl(ROOT / "runs" / run / "scores.jsonl")}
    groups = {p["id"]: p["groups"] for p in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")}
    answers = [{p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / v / "predictions.jsonl")} for v in config["voters"]]
    voters = [{s["id"]: s["correct"] for s in read_jsonl(ROOT / "runs" / v / "scores.jsonl")} for v in config["voters"]]
    if config["repair"]:  # the vote sees the repaired answers, so these count
        for e in load_split(config["split"], config["sample"]):
            for sql, right in zip([a[e.id] for a in answers], voters):
                if not right[e.id] and (fixed := repair(db_path(e.db_id), sql)) != sql:
                    right[e.id] = score_prediction(db_path(e.db_id), e.gold_sql, fixed).correct
    n = len(voted)
    share = lambda ids: f"{100 * len(ids) / n:.1f}%"
    some = [i for i in voted if any(v[i] for v in voters)]
    print(f"{run}: single voters {', '.join(f'{100 * sum(v.values()) / n:.1f}' for v in voters)}")
    print(f"   at least one voter right (after repair): {share(some)}; vote right: {share([i for i in voted if voted[i]['correct']])}")
    print(f"   vote wrong although one was right: {share([i for i in some if not voted[i]['correct']])}")
    print("   accuracy by the share of voters in the winning group:")
    size = {i: g[0] if g else 0 for i, g in groups.items()}
    for k, count in sorted(Counter(size.values()).items(), reverse=True):
        print(f"      {k} of {len(voters)}: {count} questions, {100 * sum(voted[i]['correct'] for i in size if size[i] == k) / count:.0f}% right")

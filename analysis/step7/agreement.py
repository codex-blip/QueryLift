"""The vote of the demo: does stopping early change it, and how often is it right when so many answers agree?

The demo asks the 9 voters one after another and stops as soon as the vote is decided. This replays it with the saved answers of the
fine-tuned model. The colours on the page are chosen on val. The numbers on dev (the final test) are only reported. Needs no GPU.
It also writes agreement.json, and a test compares the page of the demo with it.

python analysis/step7/agreement.py         # about 20 s
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from querylift.assistant import same_result
from querylift.correct import decided, is_empty, repair, run_once, vote
from querylift.data import ROOT, db_path, load_split
from querylift.evaluator import score_prediction
from querylift.runs import read_jsonl, write_json

VOTES = {"val": "val_votefound_prompts9_t0.5_repair_ft-r16_all-11936", "dev": "dev_votefound_9_ft-r16_all-11936"}


LEVELS = {"high": (1, 2), "medium": (0.8, 1), "low": (1e-9, 0.8)}  # share of equal answers, from and below. The same as in app/static/app.js


def replay(job: tuple[str, str, list[str | None]]) -> tuple[str | None, int, int, bool, bool]:
    """The chosen query, how many answers agree with it, how many were asked for, whether it finds nothing, and whether it is right."""
    db_id, gold, answers = job
    path, results, asked = db_path(db_id), {}, []
    for answer in answers:
        asked.append(repair(path, answer, results))
        run_once(path, asked[-1], results)
        winner, groups = vote(path, asked, found_first=True, results=results)
        if decided(groups, len(answers) - len(asked), results[asked[winner]]):
            break
    agree = sum(same_result(results[sql], results[asked[winner]]) for sql in asked)
    return asked[winner], agree, len(asked), is_empty(results[asked[winner]]), score_prediction(path, gold, asked[winner]).correct


if __name__ == "__main__":
    counts = {}
    for split, run in VOTES.items():
        voters = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))["voters"]
        answers = [{p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / v / "predictions.jsonl")} for v in voters]
        saved = {p["id"]: p["pred_sql"] for p in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")}
        examples = load_split(split)
        with ProcessPoolExecutor(8) as pool:
            replayed = list(pool.map(replay, [(e.db_id, e.gold_sql, [a[e.id] for a in answers]) for e in examples], chunksize=4))
        other = [e.id for e, (sql, *_) in zip(examples, replayed) if sql != saved[e.id]]
        n = len(examples)
        print(f"\n{split}: {n} questions, {sum(asked for _, _, asked, *_ in replayed) / n:.2f} answers per question, "
              f"{100 * sum(right for *_, right in replayed) / n:.1f}% right, {len(other)} chosen differently than by all 9 {other[:5]}")
        levels = defaultdict(list)
        for _, agree, asked, _, right in replayed:
            levels[agree, asked].append(right)
        print("| answers that agree | questions | right |\n|---|---|---|")
        for (agree, asked), rights in sorted(levels.items(), key=lambda x: (-x[0][0] / x[0][1], x[0][1])):
            print(f"| {agree} of {asked} | {len(rights)} | {100 * sum(rights) / len(rights):.0f}% |")
        for name, (low, high) in LEVELS.items():
            rights = [r for (agree, asked), rs in levels.items() if low <= agree / asked < high for r in rs]
            counts.setdefault(split, {})[name] = {"questions": len(rights), "right": sum(rights)}
            print(f"| {name}: from {100 * low:.0f}% on | {len(rights)} | {100 * sum(rights) / len(rights):.0f}% |")
        for name, nothing in (("all agree and find something", False), ("all agree and find nothing", True)):
            rights = [right for _, agree, asked, empty, right in replayed if agree == asked and empty == nothing]
            print(f"| {name} | {len(rights)} | {100 * sum(rights) / len(rights):.0f}% |")
    write_json(ROOT / "analysis" / "step7" / "agreement.json", counts)

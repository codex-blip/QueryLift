"""The tables of the final test: all 18 variants on dev, the 2 x 2 ablation, and the same without related databases.

Written before the final test was finished, except the part after "added later". Run after scripts/final_test.py.

python analysis/step6/table.py
"""
from __future__ import annotations

import json
from collections import defaultdict

from querylift.data import ROOT, SPLITS, load_split
from querylift.retrieval import used_tables
from querylift.runs import INVALID, read_jsonl
from querylift.stats import accuracy, difference

END = "_ft-r16_all-11936"
METHODS = {
    "one": ("one answer", "rag_none_0", 1), "tables5": ("only the 5 best tables", "rag_none_0_tables5", 1),
    "random3": ("3 random examples", "rag_random_3", 1), "similar3": ("3 similar examples", "rag_embed_masked_3", 1),
    "retry": ("alias rule, then retry with hint", "rag_none_0{end}_fix_repair_hint_3", None),
    "first_9": ("first that finds something", "first_9", None), "vote_9": ("vote, all 9", "vote_9", 9),
    "votefound_9": ("vote, all 9, empty results last", "votefound_9", 9),
    "votefound_5": ("vote, 5 prompts, empty results last", "votefound_5", 5),
}


# One answer, the alias rule alone, first that finds something. The last one contains the rule too.
SHARES = {
    ("dev", "original"): ("dev_rag_none_0", "dev_rag_none_0_fix_repair", "dev_first_9"),
    ("dev", "fine-tuned"): (f"dev_rag_none_0{END}", f"dev_rag_none_0{END}_fix_repair", f"dev_first_9{END}"),
    ("val", "original"): ("val_ddl_inline", "val_ddl_inline_fix_repair", "val_first_prompts9_t0.5_repair"),
    ("val", "fine-tuned"): (f"val_rag_none_0{END}", f"val_rag_none_0{END}_fix_repair", f"val_first_prompts9_t0.5_repair{END}"),
}
NO_RULE = {  # first that finds something, but no answer is repaired
    ("dev", "original"): "dev_first_9_norule", ("dev", "fine-tuned"): f"dev_first_9_norule{END}",
    ("val", "original"): "val_first_prompts9_t0.5", ("val", "fine-tuned"): f"val_first_prompts9_t0.5{END}",
}


def folder(method: str, tuned: bool, split: str = "dev"):
    name, end = METHODS[method][1], END if tuned else ""
    return ROOT / "runs" / f"{split}_{name.format(end=end) if '{end}' in name else name + end}"


def answers_per_question(method: str, tuned: bool) -> float:
    rows = read_jsonl(folder(method, tuned) / "predictions.jsonl")
    if method == "retry":
        return 1 + sum(r["calls"] for r in rows) / len(rows)
    return sum(r["asked"] for r in rows) / len(rows) if method == "first_9" else METHODS[method][2]


def show(d) -> str:
    return f"{d.estimate:+.1f} [{d.low:+.1f}, {d.high:+.1f}]"


if __name__ == "__main__":
    scores = {(m, t): read_jsonl(folder(m, t) / "scores.jsonl") for m in METHODS for t in (False, True)}
    base = scores["one", False]
    print("| model | method | accuracy | difference to the baseline | difference to one answer of the same model | better / worse than the baseline "
          "| invalid SQL | answers | gold not empty | gold not ambiguous |\n|---|---|---|---|---|---|---|---|---|---|")
    right = {s["id"]: s["correct"] for s in base}
    for tuned in (False, True):
        for m, (label, *_) in METHODS.items():
            mine, summary = scores[m, tuned], json.loads((folder(m, tuned) / "summary.json").read_text(encoding="utf-8"))
            better = sum(s["correct"] and not right[s["id"]] for s in mine)
            worse = sum(right[s["id"]] and not s["correct"] for s in mine)
            print(f"| {'fine-tuned' if tuned else 'original'} | {label} | {accuracy(mine)} | {show(difference(mine, base))} | "
                  f"{show(difference(mine, scores['one', tuned]))} | {better} / {worse} | {100 * sum(s['pred_status'] in INVALID for s in mine) / len(mine):.1f}% | "
                  f"{answers_per_question(m, tuned):.2f} | {summary['gold_not_empty']['percent']:.1f} | {summary['gold_not_ambiguous']['percent']:.1f} |")

    print("\nFine-tuned minus original, same method")
    for m, (label, *_) in METHODS.items():
        print(f"| {label} | {show(difference(scores[m, True], scores[m, False]))} |")

    related = set(json.loads((SPLITS / "manifest_dev.json").read_text(encoding="utf-8"))["related_databases_in_train"])
    print(f"\nWithout the databases related to a train database ({', '.join(sorted(related))})")
    print("| model | method | related: questions | accuracy | not related: questions | accuracy | difference to the baseline there |\n|---|---|---|---|---|---|---|")
    for m in ("one", "first_9"):
        for tuned in (False, True):
            near = [s for s in scores[m, tuned] if s["db_id"] in related]
            far = [s for s in scores[m, tuned] if s["db_id"] not in related]
            base_far = [s for s in base if s["db_id"] not in related]
            print(f"| {'fine-tuned' if tuned else 'original'} | {METHODS[m][0]} | {len(near)} | {100 * sum(s['correct'] for s in near) / len(near):.1f} | "
                  f"{len(far)} | {accuracy(far)} | {show(difference(far, base_far))} |")

    main = [("one", False), ("first_9", False), ("one", True), ("first_9", True)]
    needed = {e.id: len({t.lower() for t in used_tables(e.gold_sql)}) for e in load_split("dev")}
    for s in [s for v in main for s in scores[v]]:
        s["tables in the gold query"] = needed[s["id"]]
    for key in ("hardness", "db_id", "tables in the gold query"):
        print(f"\n| {key} | questions | " + " | ".join(f"{'fine-tuned' if t else 'original'}, {METHODS[m][0]}" for m, t in main) + " |\n|" + "---|" * 6)
        for value in sorted({s[key] for s in base}):
            cells = [[s["correct"] for s in scores[v] if s[key] == value] for v in main]
            print(f"| {value} | {len(cells[0])} | " + " | ".join(f"{100 * sum(c) / len(c):.1f}" for c in cells) + " |")

    # Added later: seen questions, the interaction of the 2 x 2 ablation, and agreement as a confidence signal
    def plain(text: str) -> str:
        return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())

    seen = {plain(e.question) for e in load_split("train")}
    known = {e.id for e in load_split("dev") if plain(e.question) in seen}
    print(f"\nWithout the {len(known)} questions that also occur in train: " + ", ".join(
        f"{100 * sum(s['correct'] for s in scores[v] if s['id'] not in known) / (len(base) - len(known)):.1f}" for v in main))

    # The gain from the method with the fine-tuned model minus the gain with the original model. As two "runs" whose difference is
    # wanted, every question gets the sum of two answers on each side; difference() needs true or false, so it is computed in halves.
    ids = [s["id"] for s in base]
    correct = {v: {s["id"]: bool(s["correct"]) for s in scores[v]} for v in main}
    half = [{"id": f"{i}/{n}", "db_id": s["db_id"], "correct": correct[v][i]}
            for n, v in enumerate((("first_9", True), ("one", False))) for i, s in zip(ids, base)]
    other = [{"id": f"{i}/{n}", "db_id": s["db_id"], "correct": correct[v][i]}
             for n, v in enumerate((("one", True), ("first_9", False))) for i, s in zip(ids, base)]
    d = difference(half, other)  # twice as many rows, so everything is half as big
    print(f"Interaction, first that finds something x fine-tuning: {2 * d.estimate:+.1f} [{2 * d.low:+.1f}, {2 * d.high:+.1f}]")

    print("\n'First that finds something' is two things: the alias rule and asking again. They repair many of the same failures\n"
          "| split | model | one answer | rule only | asking again only | both | the rule after asking again | asking again after the rule | answers without / with the rule |\n|" + "---|" * 9)
    read = lambda run: read_jsonl(ROOT / "runs" / run / "scores.jsonl")
    asked = lambda run: sum(r["asked"] for r in read_jsonl(ROOT / "runs" / run / "predictions.jsonl")) / len(read(run))
    for (split, model), runs in SHARES.items():
        one, rule, both = map(read, runs)
        again = read(NO_RULE[split, model])
        print(f"| {split} | {model} | {accuracy(one)} | " + " | ".join(f"{accuracy(r)}, {show(difference(r, one))}" for r in (rule, again, both))
              + f" | {show(difference(both, again))} | {show(difference(both, rule))} | {asked(NO_RULE[split, model]):.2f} / {asked(runs[2]):.2f} |")
    original, tuned = SHARES["dev", "original"], SHARES["dev", "fine-tuned"]
    print(f"dev, fine-tuned model, one answer, minus original model with the rule: {show(difference(read(tuned[0]), read(original[1])))}, "
          f"with the rule and asking again: {show(difference(read(tuned[0]), read(original[2])))}")
    print("dev, vote of all 9, empty results last, minus the rule alone: " + ", ".join(
        f"{model} {show(difference(scores['votefound_9', t], read(SHARES['dev', model][1])))}" for model, t in (("original", False), ("fine-tuned", True))))

    print("\nFine-tuned, vote of all 9, empty results last\n| voters that agree | questions | right |\n|---|---|---|")
    levels = defaultdict(list)
    for row, s in zip(read_jsonl(folder("votefound_9", True) / "predictions.jsonl"), scores["votefound_9", True]):
        assert row["id"] == s["id"]
        levels[max(row["groups"], default=0) if row["winner"] is not None else 0].append(s["correct"])
    for n in sorted(levels, reverse=True):
        print(f"| {n} | {len(levels[n])} | {100 * sum(levels[n]) / len(levels[n]):.0f}% |")

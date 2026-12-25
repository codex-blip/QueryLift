"""Step 6: run every variant of data/splits/final_plan.json once on the Spider dev set. The same command continues after a stop.

It also makes the two variants that were added after the plan, from the same answers: the alias rule alone, and asking again
without the rule.

python scripts/final_test.py                 # about 1.5 hours on the GPU
"""
from __future__ import annotations

import subprocess
import sys
import time

from querylift.data import ROOT, load_split

ADAPTER = "r16_all/step_11936"


def python(*args: str) -> None:
    print("\n$", " ".join(args), flush=True)
    for attempt in range(3):  # a crash is repeated with the same settings; finished batches are kept
        if subprocess.run([sys.executable, *args], cwd=ROOT).returncode == 0:
            return
        time.sleep(10)
    raise SystemExit("failed three times")


def main() -> None:
    load_split("dev")  # stops here if dev is still closed
    runs = ROOT / "runs"
    if not (ROOT / "data" / "retrieval" / "examples_dev.json").exists():
        python("scripts/retrieve_examples.py", "--split", "dev")
    if not (ROOT / "data" / "retrieval" / "tables_dev.json").exists():
        python("scripts/retrieve_tables.py", "--split", "dev")
    for adapter, end in (([], ""), (["--adapter", ADAPTER], f"_ft-{ADAPTER.replace('/step_', '-')}")):
        ask = ["scripts/answer_rag.py", "--split", "dev", *adapter]
        python(*ask, "--methods", "none", "--k", "0")
        python(*ask, "--methods", "none", "--k", "0", "--tables", "5")
        python(*ask, "--methods", "none", "--k", "0", "--tables", "3")
        python(*ask, "--methods", "random", "embed_masked", "--k", "3")
        python("scripts/sample_answers.py", "--split", "dev", "--temperature", "0.5", "--n", "4", *adapter)
        one = f"dev_rag_none_0{end}"
        if not (runs / f"{one}_fix_repair_hint_3" / "summary.json").exists():
            python("scripts/self_correct.py", one, "--feedback", "hint", "--repair")
        if not (runs / f"{one}_fix_repair" / "summary.json").exists():
            python("scripts/self_correct.py", one, "--rounds", "0", "--repair")
        prompts = [one, *(f"dev_rag_{m}{end}" for m in ("none_0_tables5", "none_0_tables3", "random_3", "embed_masked_3"))]
        voters = [*prompts, *(f"dev_ddl_inline_t0.5_s{seed}{end}" for seed in (1, 2, 3, 4))]
        for pick, among, name in (("first", voters, "first_9"), ("vote", voters, "vote_9"), ("vote_found", voters, "votefound_9"),
                                  ("vote_found", prompts, "votefound_5"), ("first", voters, "first_9_norule")):
            if not (runs / f"dev_{name}{end}" / "summary.json").exists():
                rule = [] if name.endswith("norule") else ["--repair"]
                python("scripts/vote.py", *rule, "--pick", pick, "--name", f"dev_{name}{end}", *among)
    print("\nall variants are finished")


if __name__ == "__main__":
    main()

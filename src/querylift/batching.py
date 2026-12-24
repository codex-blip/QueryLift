"""Answer every question of a split in batches, and continue where we stopped after an interruption."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from .answers import extract_sql
from .data import load_split
from .runs import save_predictions, write_json, write_jsonl

MAX_BATCH_TOKENS = 16_000  # prompt tokens per batch, padding included; keeps us inside 6 GB
MAX_BATCH_SIZE = 32


def make_batches(lengths: list[int], max_tokens: int = MAX_BATCH_TOKENS, max_size: int = MAX_BATCH_SIZE) -> list[list[int]]:
    """Group prompts of similar length, longest first. The same lengths always give the same batches."""
    batches: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        # The first prompt of a batch is its longest, so all others are padded to its length.
        if batches and len(batches[-1]) < max_size and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= max_tokens:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def _read_partial(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # we were stopped while writing this line
            break
    return rows


def answer_split(
    generator, run_dir: Path, split: str, make_prompt: Callable[[str, str], str | list[dict]], config: dict,
    sample: int | None = None, batch_size: int = MAX_BATCH_SIZE,
) -> None:
    """Write run_dir/predictions.jsonl. `make_prompt` gets only (db_id, question), so it cannot see the gold SQL.

    After an interruption, call it again with the same arguments. Finished batches are kept, and an
    unfinished batch is repeated as a whole, because the other prompts in a batch can change an answer.
    """
    examples = load_split(split, sample)
    prompts = [make_prompt(e.db_id, e.question) for e in examples]
    config = {
        "split": split, "sample": sample, **config, **generator.settings(),
        "max_batch_tokens": MAX_BATCH_TOKENS, "max_batch_size": batch_size,
        "prompts_sha256": hashlib.sha256("\0".join(p if isinstance(p, str) else json.dumps(p) for p in prompts).encode("utf-8")).hexdigest(),
    }
    config_file, partial = run_dir / "config.json", run_dir / "partial.jsonl"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError(f"{run_dir} was made with other settings; use a new run name")
    if (run_dir / "predictions.jsonl").exists():
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(config_file, config)

    done = {row["id"]: row for row in _read_partial(partial)}
    write_jsonl(partial, done.values())
    with partial.open("a", encoding="utf-8", newline="\n") as f:
        for batch in make_batches(generator.count_tokens(prompts), max_size=batch_size):
            if all(examples[i].id in done for i in batch):
                continue
            for i, answer in zip(batch, generator.generate([prompts[i] for i in batch])):
                done[examples[i].id] = row = {
                    "id": examples[i].id, "pred_sql": extract_sql(generator.answer_start + answer.text), "gen_ms": None,
                    "answer": answer.text, "prompt_tokens": answer.prompt_tokens, "new_tokens": answer.new_tokens,
                    "finished": answer.finished,
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
    save_predictions(run_dir, config, [done[e.id] for e in examples])
    partial.unlink()

import gc
import hashlib
import inspect
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, namedtuple

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from querylift.batching import answer_split, make_batches
from querylift.data import SPLITS, FinalTestLocked, load_split

MAX_TOKENS, MAX_SIZE = (inspect.signature(make_batches).parameters[name].default for name in ("max_tokens", "max_size"))
SAMPLE = 6
CONFIG = {"format": "ddl"}

Answer = namedtuple("Answer", "text prompt_tokens new_tokens finished")
Run = namedtuple("Run", "directory calls predictions")


def on_the_split(test):
    missing = not (SPLITS / "manifest.json").exists()
    return pytest.mark.data(pytest.mark.skipif(missing, reason="run the data scripts first")(test))


def digest(text):
    return hashlib.md5(text.encode()).hexdigest()


def make_prompt(db_id, question):
    return f"{db_id}\n{question}"


def sql_for(prompt):
    return f"SELECT '{digest(prompt)} \u2028\x85\r\n é\ud800'"


class FakeGenerator:
    """Its answers depend only on the prompt. Call number `fail_at` raises."""
    answer_start = ""

    def __init__(self, fail_at=None, error=KeyboardInterrupt, **extra):
        self.calls, self.fail_at, self.error, self.extra = [], fail_at, error, extra

    def settings(self):
        return {"model": "fake", **self.extra}

    def count_tokens(self, prompts):
        return [MAX_TOKENS // 2 - int(digest(p)[:2], 16) for p in prompts]

    def generate(self, prompts):
        if len(self.calls) == self.fail_at:
            raise self.error("stopped by the test")
        self.calls.append(list(prompts))
        return [Answer(f"{sql_for(p)};\nDone.", 9, 5, True) for p in prompts]


def answer(run_dir, generator=None, make_prompt=make_prompt, config=CONFIG, sample=SAMPLE):
    generator = generator or FakeGenerator()
    answer_split(generator, run_dir, "val", make_prompt, config, sample=sample)
    return generator


def read_rows(run_dir):
    return [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]


def snapshot(directory):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """A run without interruption."""
    directory = tmp_path_factory.mktemp("full") / "run"
    calls = answer(directory).calls
    assert len(calls) >= 3 and max(map(len, calls)) > 1
    return Run(directory, calls, (directory / "predictions.jsonl").read_bytes())


# Batches


def check_batches(batches, lengths, max_tokens, max_size):
    assert sorted(itertools.chain(*batches)) == list(range(len(lengths)))
    for batch in batches:
        assert 1 <= len(batch) <= max_size
        assert len(batch) == 1 or max(lengths[i] for i in batch) * len(batch) <= max_tokens


@pytest.mark.parametrize("lengths, max_tokens, max_size", [
    ([], 100, 4), ([7], 100, 4), ([10] * 9, 100, 4), ([25] * 8, 100, 9), ([26] * 8, 100, 9), ([5, 300, 5, 301, 5], 100, 4),
    ([101] * 3, 100, 4), ([100, 100], 100, 4), ([10] * 5, 100, 1), ([0] * 5, 100, 4), ([1, 2, 50, 3, 99, 4], 100, 6),
    (list(range(1, 60)), 100, 8), (list(range(60, 0, -1)), 100, 8), ([1] * 7, 1, 7),
], ids=["nothing", "one", "limited by size", "exactly full", "just too full", "some too long", "all too long",
        "one fills a batch", "size one", "length zero", "mixed", "rising", "falling", "smallest limit"])
def test_batches(lengths, max_tokens, max_size):
    batches = make_batches(lengths, max_tokens, max_size)
    check_batches(batches, lengths, max_tokens, max_size)
    for i, length in enumerate(lengths):
        assert length <= max_tokens or [i] in batches


@settings(max_examples=200, deadline=None, derandomize=True)
@given(lengths=st.lists(st.integers(0, 60), max_size=40), max_tokens=st.integers(1, 200), max_size=st.integers(1, 10))
def test_batches_of_any_lengths(lengths, max_tokens, max_size):
    batches = make_batches(lengths, max_tokens=max_tokens, max_size=max_size)
    check_batches(batches, lengths, max_tokens, max_size)
    assert make_batches(lengths, max_tokens=max_tokens, max_size=max_size) == batches


def test_default_limits():
    rng = random.Random(0)
    lengths = [rng.choice([rng.randint(1, 300), rng.randint(1, 2 * MAX_TOKENS)]) for _ in range(500)]
    check_batches(make_batches(lengths), lengths, MAX_TOKENS, MAX_SIZE)


# A run without interruption


@on_the_split
def test_every_example_gets_its_own_answer(full):
    examples = load_split("val", sample=SAMPLE)
    rows = read_rows(full.directory)
    assert [row["id"] for row in rows] == [e.id for e in examples]
    assert [row["pred_sql"] for row in rows] == [sql_for(make_prompt(e.db_id, e.question)) for e in examples]
    assert json.loads((full.directory / "config.json").read_text(encoding="utf-8")).items() >= CONFIG.items()


@on_the_split
def test_generate_is_called_once_per_batch(full):
    prompts = [make_prompt(e.db_id, e.question) for e in load_split("val", sample=SAMPLE)]
    batches = make_batches(FakeGenerator().count_tokens(prompts))
    assert sorted(map(sorted, full.calls)) == sorted(sorted(prompts[i] for i in batch) for batch in batches)


@on_the_split
def test_whole_split_in_its_order(tmp_path):
    answer(tmp_path, sample=None)
    examples = load_split("val")
    rows = read_rows(tmp_path)
    assert [row["id"] for row in rows] == [e.id for e in examples]
    assert [row["pred_sql"] for row in rows] == [sql_for(make_prompt(e.db_id, e.question)) for e in examples]


@on_the_split
def test_make_prompt_gets_only_database_and_question(tmp_path):
    seen = []

    def spy(*args, **kwargs):
        seen.append(dict(inspect.signature(make_prompt).bind(*args, **kwargs).arguments))
        return make_prompt(*args, **kwargs)

    answer(tmp_path, make_prompt=spy)
    for e in load_split("val", sample=SAMPLE):
        assert {"db_id": e.db_id, "question": e.question} in seen
    assert len({tuple(arguments.values()) for arguments in seen}) == SAMPLE


@on_the_split
def test_equal_prompts_still_give_one_row_each(tmp_path):
    generator = answer(tmp_path, make_prompt=lambda db_id, question: "the same")
    assert sum(map(len, generator.calls)) == SAMPLE
    assert [row["id"] for row in read_rows(tmp_path)] == [e.id for e in load_split("val", sample=SAMPLE)]


@on_the_split
@pytest.mark.parametrize("start, text, sql", [
    ("", "", None), ("", "```sql\nSELECT 1;\n```\nDone; bye.", "SELECT 1"), ("SELECT", " a FROM t\n```", "SELECT a FROM t"),
    ("```sql\n", "SELECT 'a;b'\n```", "SELECT 'a;b'"), ("SELECT", "", "SELECT"),
], ids=["nothing", "complete answer", "begun with SELECT", "begun with a fence", "nothing after SELECT"])
def test_the_sql_comes_from_the_whole_answer(tmp_path, start, text, sql):
    generator = FakeGenerator()
    generator.answer_start = start
    generator.generate = lambda prompts: [Answer(text, 9, 5, False) for _ in prompts]
    answer(tmp_path, generator)
    assert [row["pred_sql"] for row in read_rows(tmp_path)] == [sql] * SAMPLE


@on_the_split
def test_a_complete_run_is_left_alone(full):
    before = snapshot(full.directory)
    assert answer(full.directory, FakeGenerator(fail_at=0, error=AssertionError)).calls == []
    assert snapshot(full.directory) == before


# Interruptions


def interrupt(run_dir, finished_batches, error=KeyboardInterrupt):
    """Stops a run after so many more batches. Returns the file with the finished answers, or None."""
    generator = FakeGenerator(finished_batches, error)
    with pytest.raises(error):
        answer(run_dir, generator)
    assert len(generator.calls) == finished_batches
    return max((p for p in run_dir.iterdir() if p.name != "config.json"), key=lambda p: p.stat().st_size, default=None)


@on_the_split
@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError, MemoryError])
def test_finished_batches_are_kept(full, tmp_path, error):
    for finished in range(len(full.calls)):
        run_dir = tmp_path / str(finished)
        interrupt(run_dir, finished, error)
        assert answer(run_dir).calls == full.calls[finished:]
        assert (run_dir / "predictions.jsonl").read_bytes() == full.predictions


@on_the_split
def test_one_batch_per_attempt(full, tmp_path):
    for _ in full.calls[1:]:
        interrupt(tmp_path, 1)
    assert answer(tmp_path).calls == full.calls[-1:]
    assert (tmp_path / "predictions.jsonl").read_bytes() == full.predictions


@on_the_split
def test_a_file_cut_anywhere_is_repaired(full, tmp_path):
    last = len(full.calls) - 1
    sizes = []
    for finished in range(1, last + 1):
        partial = interrupt(tmp_path / f"after {finished}", finished)
        sizes.append(partial.stat().st_size)
    content = partial.read_bytes()
    line_ends = [i + 1 for i, byte in enumerate(content) if byte == ord("\n")]
    for cut in sorted({0, 1, len(content) // 3} | {end + shift for end in line_ends for shift in (-9, -1, 0, 1)}):
        run_dir = tmp_path / f"cut at {cut}"
        shutil.copytree(partial.parent, run_dir)
        (run_dir / partial.name).write_bytes(content[:cut])
        calls = answer(run_dir).calls
        kept = sum(size <= cut for size in sizes)
        assert calls == full.calls[kept:] or (cut + 1 in sizes and calls == full.calls[kept + 1:]), cut
        assert (run_dir / "predictions.jsonl").read_bytes() == full.predictions, cut


@on_the_split
@pytest.mark.parametrize("lost", [1, 2, 40], ids=["last newline", "last two characters", "half a line"])
def test_work_after_a_cut_survives_the_next_interruption(full, tmp_path, lost):
    partial = interrupt(tmp_path, 1)
    partial.write_bytes(partial.read_bytes()[:-lost])
    generator = FakeGenerator(fail_at=1)
    with pytest.raises(KeyboardInterrupt):
        answer(tmp_path, generator)
    done = full.calls.index(generator.calls[0]) + 1
    assert answer(tmp_path).calls == full.calls[done:]
    assert (tmp_path / "predictions.jsonl").read_bytes() == full.predictions


def run_until_line(n, function):
    """Raises KeyboardInterrupt before the n-th line that runs in querylift.batching or querylift.runs, as Ctrl+C could."""
    lines = 0

    def trace(frame, event, arg):
        nonlocal lines
        if frame.f_globals.get("__name__") not in ("querylift.batching", "querylift.runs"):
            return None
        if event == "line":
            lines += 1
            if lines == n:
                raise KeyboardInterrupt
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        function()
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(previous)
    gc.collect()  # closes files that the interrupted frames still hold
    return lines


@on_the_split
def test_interrupted_at_any_line(full, tmp_path):
    lines = run_until_line(None, lambda: answer(tmp_path / "whole"))
    different = []
    for n in range(1, lines + 1, max(1, lines // 20)):
        run_dir = tmp_path / str(n)
        assert run_until_line(n, lambda: answer(run_dir)) == n
        answer(run_dir)
        if (run_dir / "predictions.jsonl").read_bytes() != full.predictions:
            different.append(f"line {n} of {lines}: {(run_dir / 'predictions.jsonl').stat().st_size} bytes")
    assert different == []


# Another run in the same folder


@on_the_split
@pytest.mark.parametrize("finished_batches", [None, 1], ids=["complete run", "interrupted run"])
@pytest.mark.parametrize("change", [
    {"generator": FakeGenerator(temperature=0.7)}, {"config": {"format": "names"}}, {"config": {}},
    {"config": {**CONFIG, "seed": 1}}, {"make_prompt": lambda db_id, question: make_prompt(db_id, question) + " "},
    {"make_prompt": lambda db_id, question: make_prompt(db_id, question).removesuffix("?")}, {"sample": SAMPLE + 1},
    {"sample": SAMPLE - 1},
], ids=["model settings", "config value", "config key missing", "config key added", "every prompt", "some prompts",
        "larger sample", "smaller sample"])
def test_other_settings_or_prompts_are_refused(full, tmp_path, finished_batches, change):
    run_dir = tmp_path / "run"
    if finished_batches is None:
        shutil.copytree(full.directory, run_dir)
    else:
        interrupt(run_dir, finished_batches)
    before = snapshot(run_dir)
    generator = change.get("generator") or FakeGenerator()
    with pytest.raises(ValueError):
        answer(run_dir, **{**change, "generator": generator})
    assert generator.calls == []
    assert snapshot(run_dir) == before
    answer(run_dir)
    assert (run_dir / "predictions.jsonl").read_bytes() == full.predictions


# Samples of a split


@on_the_split
@pytest.mark.parametrize("n", [1, 7, 100, 1000])
def test_sample_has_n_different_examples_of_the_split(n):
    split = {e.id: e for e in load_split("val")}
    sample = load_split("val", sample=n)
    assert len(sample) == len({e.id for e in sample}) == n
    assert all(split[e.id] == e for e in sample)


@on_the_split
def test_sample_is_spread_irregularly_over_the_split():
    position = {e.id: i for i, e in enumerate(load_split("val"))}
    drawn = sorted(position[e.id] for e in load_split("val", sample=100))
    thirds = Counter(3 * i // len(position) for i in drawn)
    assert all(10 <= thirds[part] <= 57 for part in range(3))
    assert len({b - a for a, b in itertools.pairwise(drawn)}) > 8


@on_the_split
def test_sample_is_the_same_every_time():
    random.seed(1)
    first = [e.id for e in load_split("val", sample=50)]
    random.seed(2)
    assert [e.id for e in load_split("val", sample=50)] == first
    code = "from querylift.data import load_split; print(*(e.id for e in load_split('val', sample=50)))"
    other_process = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": "7"},
                                   capture_output=True, text=True, check=True)
    assert other_process.stdout.split() == first


@on_the_split
def test_no_sample_means_the_whole_split():
    split = load_split("val")
    assert load_split("val", sample=None) == split
    assert {e.id for e in load_split("val", sample=len(split))} == {e.id for e in split}


@pytest.mark.parametrize("name", ["dev", "test"])
def test_a_sample_of_the_final_test_is_locked_too(tmp_path, name, monkeypatch):
    monkeypatch.setattr("querylift.data.SPLITS", tmp_path)  # without a saved plan
    with pytest.raises(FinalTestLocked):
        load_split(name, sample=1)
    with pytest.raises(FinalTestLocked):
        answer_split(FakeGenerator(), tmp_path / "run", name, make_prompt, CONFIG, sample=1)

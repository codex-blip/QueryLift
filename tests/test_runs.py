import hashlib
import json
import random
import sqlite3
from dataclasses import asdict

import pytest

from querylift import runs
from querylift.data import Example, FinalTestLocked, load_split


def example(i, **kw):
    base = dict(id=f"e{i}", db_id="d1", question="q", gold_sql="SELECT 1", hardness="easy",
                gold_empty=False, order_ambiguous=False)
    return Example(**{**base, **kw})


def score(i, correct, status="ok", reason=None, **kw):
    base = dict(id=f"e{i}", db_id="d1", hardness="easy", correct=correct, pred_status=status,
                reason=reason or ("match" if correct else "values"), pred_error=None,
                gold_empty=False, ordered=False, exec_ms=float(i))
    return {**base, **kw}


def test_summary_counts():
    examples = [example(1), example(2, order_ambiguous=True), example(3), example(4), example(5)]
    scores = [
        score(1, True), score(2, False), score(3, False, "error", "error", hardness="hard"),
        score(4, False, "timeout", "timeout", db_id="d2"), score(5, True, gold_empty=True),
    ]
    predictions = [{"id": f"e{i}", "pred_sql": "x", "gen_ms": ms} for i, ms in zip(range(1, 6), [10, 20, 30, 40, None])]
    s = runs.summarise(scores, predictions, examples)
    assert s["execution_accuracy"] == {"correct": 2, "n": 5, "percent": 40.0}
    assert s["invalid_sql_percent"] == 20.0
    assert s["timeout_percent"] == 20.0
    assert s["gold_not_empty"] == {"correct": 1, "n": 4, "percent": 25.0}
    assert s["gold_not_ambiguous"] == {"correct": 2, "n": 4, "percent": 50.0}
    assert s["by_hardness"]["hard"] == {"correct": 0, "n": 1, "percent": 0.0}
    assert s["by_hardness"]["extra"] == {"correct": 0, "n": 0, "percent": None}
    assert s["per_database"]["d2"]["n"] == 1
    assert s["generation_latency"] == {"n": 4, "median_ms": 25, "p95_ms": 40}
    assert s["execution_latency"] == {"n": 4, "median_ms": 3.0, "p95_ms": 5.0}  # failed SQL left out, timeout kept


def small_split(tmp_path, monkeypatch, examples):
    """A tiny val split with a matching manifest."""
    text = "".join(json.dumps(asdict(e)) + "\n" for e in examples).encode()
    (tmp_path / "val.jsonl").write_bytes(text)
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256": {"val": hashlib.sha256(text).hexdigest()}}))
    monkeypatch.setattr(runs, "SPLITS", tmp_path)
    monkeypatch.setattr(runs, "load_split", lambda split, sample=None: examples)


class InProcess:
    """Stands in for ProcessPoolExecutor, so that monkeypatched paths apply."""
    def __init__(self, workers): pass
    def __enter__(self): return self
    def __exit__(self, *exc): return None
    def map(self, f, jobs, chunksize): return map(f, jobs)


def test_a_whole_run_joins_by_id_and_saves_everything(tmp_path, monkeypatch):
    for name in ("one", "two"):
        conn = sqlite3.connect(tmp_path / f"{name}.sqlite")
        conn.execute("CREATE TABLE t AS SELECT ? AS a", (name,))
        conn.commit()
        conn.close()
    examples = [example(i, db_id=db, gold_sql="SELECT a FROM t") for i, db in enumerate(["one", "two"] * 5)]
    small_split(tmp_path, monkeypatch, examples)
    monkeypatch.setattr(runs, "ProcessPoolExecutor", InProcess)
    monkeypatch.setattr(runs, "db_path", lambda db: tmp_path / f"{db}.sqlite")
    # "SELECT 'one'" is right only on database one, so a wrong join or database would change the score.
    predictions = [{"id": e.id, "pred_sql": "SELECT 'one'", "gen_ms": 1.5} for e in examples]
    predictions[0]["pred_sql"] = None
    random.Random(0).shuffle(predictions)
    runs.save_predictions(tmp_path / "r", {}, predictions)
    summary = runs.evaluate_run(tmp_path / "r", "val")
    assert summary["execution_accuracy"] == {"correct": 4, "n": 10, "percent": 40.0}
    assert summary["per_database"]["two"]["correct"] == 0
    assert summary["invalid_sql_percent"] == 10.0
    assert {s["id"] for s in runs.read_jsonl(tmp_path / "r" / "scores.jsonl")} == {e.id for e in examples}
    assert json.loads((tmp_path / "r" / "summary.json").read_text()) == summary


def test_a_changed_split_file_is_refused(tmp_path, monkeypatch):
    small_split(tmp_path, monkeypatch, [example(1)])
    (tmp_path / "val.jsonl").write_text("changed")
    runs.save_predictions(tmp_path / "r", {}, [{"id": "e1", "pred_sql": "SELECT 1"}])
    with pytest.raises(ValueError, match="manifest"):
        runs.evaluate_run(tmp_path / "r", "val")


@pytest.mark.parametrize("bad", [
    {"id": "e1"}, {"id": "e1", "pred_sql": ["SELECT 1"]}, {"pred_sql": "SELECT 1"}, {"id": 1, "pred_sql": "SELECT 1"},
    {"id": "e1", "pred_sql": "SELECT 1", "gen_ms": "12"},
], ids=["no pred_sql", "list", "no id", "number as id", "text as gen_ms"])
def test_malformed_predictions_are_refused_before_scoring(tmp_path, bad):
    with pytest.raises(ValueError):
        runs.save_predictions(tmp_path / "r", {}, [{"id": "e0", "pred_sql": "SELECT 1"}, bad])
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("ids", [["e1"], ["e1", "e2", "e2"], ["e1", "e2", "e3"], ["e1", "e3"]],
                         ids=["missing", "duplicate", "unknown", "swapped"])
def test_predictions_must_cover_the_split_exactly(tmp_path, monkeypatch, ids):
    small_split(tmp_path, monkeypatch, [example(1), example(2)])
    runs.save_predictions(tmp_path / "r", {}, [{"id": i, "pred_sql": "SELECT 1"} for i in ids])
    with pytest.raises(ValueError, match="exactly once"):
        runs.evaluate_run(tmp_path / "r", "val")


def test_predictions_are_never_overwritten(tmp_path):
    runs.save_predictions(tmp_path / "r", {"seed": 1}, [{"id": "e1", "pred_sql": "SELECT '\ud800é'"}])
    assert runs.read_jsonl(tmp_path / "r" / "predictions.jsonl")[0]["pred_sql"] == "SELECT '\ud800é'"
    assert json.loads((tmp_path / "r" / "config.json").read_text()) == {"seed": 1}
    with pytest.raises(FileExistsError):
        runs.save_predictions(tmp_path / "r", {}, [])


@pytest.mark.parametrize("name", ["dev", "test"])
@pytest.mark.parametrize("files", [[], ["dev.jsonl"], ["final_plan.json"], ["dev.jsonl", "final_plan.json"], ["manifest_dev.json", "final_plan.json"]])
def test_final_test_set_is_locked_without_a_plan(monkeypatch, tmp_path, name, files):
    monkeypatch.setattr("querylift.data.SPLITS", tmp_path)
    for file in files:
        (tmp_path / file).write_text("", encoding="utf-8")
    with pytest.raises(FinalTestLocked):
        load_split(name)


def test_the_plan_opens_dev_but_not_test(monkeypatch, tmp_path):
    monkeypatch.setattr("querylift.data.SPLITS", tmp_path)
    (tmp_path / "final_plan.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dev.jsonl").write_text(json.dumps(asdict(example(1))) + "\n", encoding="utf-8")
    (tmp_path / "manifest_dev.json").write_text(json.dumps({"plan_sha256": hashlib.sha256(b"{}").hexdigest()}), encoding="utf-8")
    assert load_split("dev") == [example(1)]
    with pytest.raises(FinalTestLocked):
        load_split("test")
    (tmp_path / "final_plan.json").write_text('{"changed": 1}', encoding="utf-8")
    with pytest.raises(FinalTestLocked):
        load_split("dev")

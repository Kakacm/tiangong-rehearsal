import json

import numpy as np
import pytest

from tiangong_rehearsal.tracking import evaluate_corpus as corpus
from tiangong_rehearsal.tracking.asset import sha


def report(sha256, *returns):
    return dict(final_sha256=sha256, after=[{"robot": {"mean_return": r}} for r in returns])


def test_checkpoint_selection_takes_best_evaluation_still_on_disk(tmp_path):
    for name, payload in (("checkpoint-001000.pt", b"a"), ("checkpoint-002000.pt", b"b"), ("initial.pt", b"i")):
        (tmp_path / name).write_bytes(payload)
    digests = {name: sha(tmp_path / name) for name in ("checkpoint-001000.pt", "checkpoint-002000.pt")}
    evaluations = {
        1000: report(digests["checkpoint-001000.pt"], 3.0, 5.0),
        2000: report(digests["checkpoint-002000.pt"], 6.0, 6.0),
        1500: report("lost", 9.0, 9.0),
    }
    for iteration, data in evaluations.items():
        (tmp_path / f"eval-{iteration:06d}.json").write_text(json.dumps(data))
    path, selection = corpus.select_checkpoint(tmp_path)
    assert path.name == "checkpoint-002000.pt"
    assert selection["evaluation"]["iteration"] == 2000 and selection["best_evaluation"]["iteration"] == 1500
    path, selection = corpus.select_checkpoint(tmp_path, "checkpoint-001000.pt")
    assert selection["selection"] == "explicit" and selection["evaluation"]["mean_return"] == 4.0
    (tmp_path / "checkpoint-001000.pt").unlink()
    (tmp_path / "checkpoint-002000.pt").unlink()
    with pytest.raises(ValueError, match="No saved checkpoint"):
        corpus.select_checkpoint(tmp_path)


def test_plan_keeps_steppable_spans_by_role_longest_first():
    span = lambda windows: dict(start=0, stop=1, first_ns=0, samples=windows + 45, windows=windows)
    index = {"records": [
        dict(source="a", split="train", spans=[span(10), span(1)]),
        dict(source="b", split="train", spans=[span(30)]),
        dict(source="c", split="eval", spans=[span(20)]),
    ]}
    roles = {"a": "train", "b": "heldout"}
    assert corpus.plan_spans(index, roles, set(corpus.ROLES), None, 0) == [
        [1, 0, "heldout"], [2, 0, "eval_split"], [0, 0, "train"]
    ]
    assert corpus.plan_spans(index, roles, {"eval_split"}, None, 0) == [[2, 0, "eval_split"]]
    assert len(corpus.plan_spans(index, roles, set(corpus.ROLES), 2, 0)) == 2


def test_span_rows_score_only_supported_steps_and_trace_drift_each_second():
    steps, metrics = 120, len(corpus.METRICS)
    values = np.zeros((steps, 2, metrics), np.float32)
    drift = corpus.METRICS.index("drift_mm")
    values[:, :, drift] = np.arange(1, steps + 1)[:, None]
    scored = np.ones((steps, 2), bool)
    scored[60:, 1] = False
    manifest = [dict(source=s, vendor="v", split="train", start=0) for s in "ab"]
    rows, traces = corpus.span_rows(
        manifest, ["train", "heldout"], values, scored, np.array([False, True]),
        np.array([0.24, 0.0]), np.array([120, 120]),
    )
    assert [row["steps"] for row in rows] == [120, 60] and rows[1]["fell"]
    assert rows[0]["final_drift_mm"] == 120 and rows[1]["drift_mm_max"] == 60
    assert rows[0]["straightness"] == pytest.approx(0.5) and rows[1]["straightness"] == 0
    assert rows[0]["near_start_ratio"] == pytest.approx(49 / 120)
    assert traces[0].tolist() == [50, 100] and traces[1].tolist() == [50]

    frames = np.concatenate([values[:, 0], values[:60, 1]])
    frame_roles = np.repeat(np.array([corpus.ROLES.index("train"), corpus.ROLES.index("heldout")], np.int8), [120, 60])
    summary = corpus.summarize(rows, frames, frame_roles, traces)
    assert summary["all"]["spans"] == 2 and summary["all"]["completed_ratio"] == 0.5
    assert summary["heldout"]["step_ratio"] == 0.5
    assert summary["all"]["drift_at"]["5s"] == dict(spans=0, standing=0, drift_p50_mm=None, drift_p95_mm=None)
    assert summary["train"]["frames"]["drift_mm"]["mean"] == pytest.approx(60.5)


def test_run_config_fills_fields_added_after_training():
    setup = {"config": {"action_mode": "body", "method": "sm", "out": "x", "codec_splits": None, "eval_panel": None, "data_seed": 7}}
    config = corpus.run_config(setup)
    assert config.data.data_seed == 7 and config.eval.long_eval_steps == 0
    assert config.task.action.mode == "body" and config.task.terminations.drift_limit is None

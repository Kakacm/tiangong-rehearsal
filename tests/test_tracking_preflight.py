import copy
import json

import numpy as np
import pytest
import torch

from tiangong_rehearsal.tracking.asset import sha
from tiangong_rehearsal.tracking.calibration.hands import apply_codec
from tiangong_rehearsal.tracking.models.sonic import policy_from_config
from tiangong_rehearsal.tracking.runners.config import PANEL_REPEATS, parse_args
from tiangong_rehearsal.tracking.runners.evaluation_metrics import clip_balanced_p95
from tiangong_rehearsal.tracking.runners.repeatability import (
    absolute_gate_intervals,
    freeze_panel,
    precision_repeats,
    repeat_statistics,
)
from tiangong_rehearsal.tracking.tasks.reference_bank import panel_spans
from tiangong_rehearsal.tracking.tasks.rewards import standing_costs


def test_named_preset_and_legacy_codec_shape(tmp_path):
    required = ["--method", "ppo", "--out", str(tmp_path)]
    historical = parse_args(required)
    assert (historical.task.action.mode, historical.algo.hand_weight, historical.task.fall_penalty) == ("passthrough", 100, 0)
    args = parse_args(required + ["--fall-penalty", "2", "--preset", "passthrough_v1"])
    assert (args.algo.context_dim, args.task.action.mode, args.algo.hand_weight, args.algo.hand_geometry) == (
        32,
        "passthrough",
        1000,
        "retarget",
    )
    task = args.task
    assert task.fall_penalty == 2 and task.terminations.drift_limit is None
    assert task.rewards["pelvis_xy"].params == dict(form="pseudo_huber", scale=0.10)
    assert [task.rewards[k].weight for k in ("stance_body_position", "arm_body_position")] == [0.5, 0.5]
    panel_run = parse_args(required + ["--preset", "passthrough_v1", "--eval-panel", "panel.json"])
    assert panel_run.algo.full_width and panel_run.eval.eval_repeats == PANEL_REPEATS
    assert not parse_args(required + ["--preset", "passthrough_v1", "--no-full-width"]).algo.full_width
    kwargs = dict(
        action_mode="passthrough", full_width=False, fsq=False, hand_weight=1000, hand_geometry="retarget"
    )
    old = policy_from_config(kwargs)
    model = policy_from_config(dict(kwargs, context_dim=32))
    params = {k: v for k, v in old.state_dict().items() if not k.startswith("control.")}
    weights = tmp_path / "legacy.pt"
    torch.save(dict(state=params, hand_geometry="retarget", hand_weight=1000, quantized=False), weights)
    apply_codec(old, weights, "cpu")
    with pytest.raises(ValueError, match="context_dim"):
        apply_codec(model, weights, "cpu")
    assert (old.token_dim, model.token_dim) == (64, 96)


def test_drift_gradients_across_observed_range():
    dist = torch.tensor([0.0, 0.05, 0.10, 0.18], dtype=torch.float64, requires_grad=True)
    pelvis = torch.stack((dist, dist * 0, dist * 0), -1)
    sole = torch.zeros(4, 2, 4, 3)
    _, legacy = standing_costs(sole, sole, pelvis, pelvis[:, :2].detach() * 0, 0.0)
    _, new = standing_costs(sole, sole, pelvis, pelvis[:, :2].detach() * 0, 0.0, "pseudo_huber100")
    torch.testing.assert_close(legacy, torch.expm1(-((dist / 0.05) ** 2)))
    torch.testing.assert_close(new, 1 - torch.sqrt(1 + (dist / 0.1) ** 2))
    (g,) = torch.autograd.grad(new.sum(), dist)
    assert torch.isfinite(g).all() and g[0] == 0 and g[3] < g[2] < -7


def test_panel_integrity_frozen_order_and_balanced_percentiles(tmp_path):
    span = dict(start=2, stop=180, first_ns=50, samples=170, windows=126)
    records = [
        dict(
            archive=f"{v}/{i}",
            source=f"{v}/episode{i}",
            vendor=v,
            sha256=f"{v}-{i}",
            spans=[span],
            split="eval",
        )
        for v in ("a", "b")
        for i in range(3)
    ]
    index = {"records": records}
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index))
    output = tmp_path / "panel.json"
    freeze_panel(path, output, 2, 125, 44)
    first = output.read_bytes()
    freeze_panel(path, output, 2, 125, 44)
    assert first == output.read_bytes()
    panel = json.loads(first)
    assert len(panel_spans(panel, index, sha(path), 125)) == 4
    for field, value in (("sha256", "different"), ("windows", 125), ("split", "train"), ("start", 3)):
        corrupt = copy.deepcopy(panel)
        corrupt["heldout"][0][field] = value
        with pytest.raises(ValueError):
            panel_spans(corrupt, index, sha(path), 125)
    repeated = copy.deepcopy(panel)
    repeated["heldout"][0] = repeated["heldout"][1]
    with pytest.raises(ValueError):
        panel_spans(repeated, index, sha(path), 125)
    with pytest.raises(ValueError):
        panel_spans(panel, index, sha(path), 126)
    values = np.full((100, 3), np.nan)
    values[:, 0] = 1
    values[0, 2] = 5
    assert clip_balanced_p95(values) == (5, 2)
    assert clip_balanced_p95(values * np.nan) == (None, 0)


def test_ci_sampling_unit_is_one_full_replay():
    trials = [
        {branch: {"quality": {"tip_mm": x, "axis_deg": None}} for branch in ("robot", "human")}
        for x in [10.0, 12.0, 14.0]
    ]
    stats = repeat_statistics(trials)["robot"]
    assert stats["tip_mm"]["n"] == 3
    assert stats["tip_mm"]["sd"] == 2
    np.testing.assert_allclose(stats["tip_mm"]["ci95"], [7.0317246, 16.9682754], rtol=1e-6)
    assert stats["axis_deg"]["ci95"] is None
    assert precision_repeats(0, 0.01) == 2
    assert precision_repeats(5, 1) == 99


def test_threshold_direction_and_uncertainty():
    stats = {
        "robot": {
            "tip_mm": {"ci95": [19.0, 20.0]},
            "axis_deg": {"ci95": [4.0, 5.1]},
            "duration_ratio": {"ci95": [0.8, 0.94]},
        },
        "human": {
            "tip_mm": {"ci95": None},
            "axis_deg": {"ci95": [5.1, 6.0]},
            "duration_ratio": {"ci95": [0.95, 0.99]},
        },
    }
    results = absolute_gate_intervals(stats)
    assert [r["status"] for r in results["robot"].values()] == ["pass", "inconclusive", "outside"]
    assert [r["status"] for r in results["human"].values()] == ["inconclusive", "outside", "pass"]

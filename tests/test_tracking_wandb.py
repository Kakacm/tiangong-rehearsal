import json
from types import SimpleNamespace

import pytest

from tiangong_rehearsal.tracking.runners.config import parse_args
from tiangong_rehearsal.tracking.runners.wandb_log import WandbLog, flatten, repeat_mean


def test_flatten_keeps_finite_numbers_and_skips_episode_lists():
    tree = {"reward": 1.5, "done": True, "policy": None, "wm": float("nan"),
            "reward_terms": {"wrist": 0.25}, "robot": {"episodes": [1, 2], "completed": 3}}
    assert flatten(tree) == {"reward": 1.5, "reward_terms/wrist": 0.25, "robot/completed": 3}


def test_repeat_mean_averages_shared_scalars():
    trials = [{"robot": {"mean_return": 1.0, "episodes": []}, "hand_angles": {"rmse": 0.2}},
              {"robot": {"mean_return": 3.0, "episodes": []}}]
    assert repeat_mean(trials) == {"robot/mean_return": 2.0}


def test_wandb_is_opt_in_and_rank_zero_only(tmp_path):
    off = parse_args(["--method", "sm", "--out", str(tmp_path)])
    assert off.log.wandb_project is None and WandbLog(off, {}, 0).run is None
    on = parse_args(["--method", "sm", "--out", str(tmp_path), "--wandb-project", "p"])
    assert WandbLog(on, {}, 1).run is None


def test_offline_run_receives_training_evaluation_and_summary(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    config = parse_args(["--method", "sm", "--out", str(tmp_path), "--wandb-project", "test"])
    scores = {"robot": {"mean_return": 1.0, "episodes": []}, "human": {"mean_return": 2.0, "episodes": []}}
    setup = dict(config={"method": "sm"}, workers=1, global_envs=128, node="n", gpu="g", torch="t",
                 asset="a", index_sha256="i", before=scores)
    log = WandbLog(config, setup, 0)
    run, logged, summary = log.run, {}, {}
    assert run.config["schema"] == 2
    assert run.config["task"]["rewards"]["body_position"]["func"] == "mdp.rewards.body_position"
    real_log, real_finish = run.log, run.finish
    monkeypatch.setattr(run, "log", lambda data, step: (logged.update(data), real_log(data, step=step)))
    monkeypatch.setattr(run, "finish", lambda: None)
    monkeypatch.setattr(type(run.summary), "update", lambda self, data: summary.update(data))
    log.train({"iteration": 1, "phys": 100, "reward": 0.5, "elapsed_s": 2.0, "reward_terms": {"wrist": 0.1}},
              {"physics": 1.0})
    eval_path = tmp_path / "eval-000001.json"
    eval_path.write_text(json.dumps({"after": [scores, scores]}))
    log.evaluation(1, eval_path)
    log.finish(dict(steps_per_s=50.0, train_s=2.0, wall_s=3.0, phase_s={"physics": 1.0}, torch_peak_mib=1.0,
                    device_peak_mib=1.0, phys_steps=100, policy_updates=1, world_updates=1, after=scores))
    real_finish()
    assert logged["train/reward"] == 0.5 and logged["train/reward_terms/wrist"] == 0.1
    assert logged["time/steps_per_s"] == 50.0 and logged["eval/human/mean_return"] == 2.0
    assert summary["final/after/robot/mean_return"] == 1.0
    assert list((tmp_path / "wandb").glob("offline-run-*"))

def test_namespace_without_project_disables_logging():
    assert WandbLog(SimpleNamespace(wandb_project=None), {}, 0).run is None

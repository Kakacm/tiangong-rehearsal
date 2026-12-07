from pathlib import Path

import pytest
import torch

from fixtures.make_reward_golden import GOLDEN, actor_gradient, cpu_env, transition
from tiangong_rehearsal.tracking.config.load import legacy_task_cfg, load_run_config
from tiangong_rehearsal.tracking.config.presets import TASKS
from tiangong_rehearsal.tracking.config.task import ACTION_MODES
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask

CASES = {name: case for name, case in torch.load(GOLDEN, map_location="cpu", weights_only=True).items()
         if case["options"]["action_mode"] in ACTION_MODES}


@pytest.mark.parametrize("mode", ["legacy", "midpoint", "residual", None])
def test_retired_action_mode_is_rejected(mode):
    from tiangong_rehearsal.tracking.config.load import run_config_dict
    from tiangong_rehearsal.tracking.runners.config import parse_args

    cfg = {"method": "sm", "out": "x"}
    with pytest.raises(ValueError):
        load_run_config(cfg if mode is None else cfg | {"action_mode": mode})
    resolved = run_config_dict(load_run_config(cfg | {"action_mode": "body"}))
    resolved["task"]["action"]["mode"] = mode
    with pytest.raises(ValueError):
        load_run_config(resolved)
    if mode is not None:
        with pytest.raises(SystemExit):
            parse_args(["--out", "x", "--method", "sm", "--action-mode", mode])


@pytest.fixture(scope="module")
def env():
    return cpu_env()


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", CASES)
def test_tracking_parity(name, env):
    case = CASES[name]
    task = TiangongTrackingTask(env, **case["options"])
    assert task.reward_manager.reward_max == case["reward_max"]
    for attr in ("action_dim", "limit_axes", "needs_reference"):
        assert getattr(task.action, attr) == getattr(task, attr) == case[attr]
    for attr in ("neutral", "scale"):
        assert getattr(task, attr) is getattr(task.action, attr)
        close(getattr(task.action, attr), case[attr])
    assert task.critic_offset == case["critic_offset"]
    for sample, expected in case["samples"]:
        actual = transition(task, sample)
        assert torch.equal(actual["fall"], expected["fall"])
        close(actual["command"], expected["command"])
        close(actual["reward"], expected["reward"])
        close(actual["alive"], expected["alive"])
        assert list(actual["terms"]) == list(expected["terms"])
        for key, value in expected["terms"].items():
            close(actual["terms"][key], value)
    if "actor_gradient" in case:
        close(actor_gradient(task, case["samples"][0][0]), case["actor_gradient"])


@pytest.mark.parametrize("name", [n for n in TASKS if n in CASES])
def test_preset_matches_flat_setup(name):
    assert TASKS[name]() == legacy_task_cfg(CASES[name]["options"])


def test_local_archived_setups():
    root = Path(__file__).resolve().parents[1] / "runs/tracking"
    paths = sorted(root.glob("body_v[123]_eval/**/setup.json"))
    if not paths:
        pytest.skip("No archived local tracking runs")
    for path in paths:
        name = path.relative_to(root).parts[0].removesuffix("_eval")
        assert load_run_config(path).task == TASKS[name]()


@pytest.mark.parametrize("name", CASES)
def test_schema_round_trip_keeps_resolved_task(tmp_path, name):
    import json

    from tiangong_rehearsal.tracking.config.load import run_config_dict

    options = CASES[name]["options"] | dict(method="ppo", out=str(tmp_path), codec_splits="splits.json")
    cfg = load_run_config({"config": options})
    data = run_config_dict(cfg)
    assert set(data) == {"schema", "task_preset", "task", "algo", "data", "eval", "log"} and data["schema"] == 2
    assert data["task"]["rewards"]["body_position"]["func"] == "mdp.rewards.body_position"
    path = tmp_path / "setup.json"
    path.write_text(json.dumps({"config": data}))
    loaded = load_run_config(path)
    assert loaded == cfg and loaded.data.codec_splits == Path("splits.json")
    assert list(loaded.task.rewards) == list(cfg.task.rewards)


def test_nested_cli_overrides_and_reward_aliases():
    from tiangong_rehearsal.tracking.config.load import run_config_dict
    from tiangong_rehearsal.tracking.mdp.manager import RewardManager
    from tiangong_rehearsal.tracking.runners.config import parse_args

    flags = ["--preset", "body_v3", "--method", "sm", "--out", "/tmp/run"]
    cfg = parse_args(flags + ["--fall-penalty", "2", "--set", "task.rewards.right_arm.weight=0.6",
                              "--set", "task.terminations.drift_limit=1.0", "--set", "algo.full_width=false"])
    assert cfg.task.fall_penalty == 2 and not cfg.algo.full_width
    assert cfg.task.terminations.drift_limit == 1.0 and cfg.task.observations.critic_reset_offset
    assert RewardManager(cfg.task).reward_max == pytest.approx(13.4)
    assert load_run_config(run_config_dict(cfg)) == cfg
    default = parse_args(flags)
    assert default.task.rewards["right_arm"].weight == 0.2 and default.algo.full_width
    changed = parse_args(flags + ["--reward-profile", "v2", "--body-position-weight", "0", "--pelvis-drift", "exp50"])
    assert "upper_joints_coarse" in changed.task.rewards and "stance_body_position" not in changed.task.rewards
    assert changed.task.rewards["pelvis_xy"].params == dict(form="exp", scale=0.05)
    assert load_run_config(run_config_dict(changed)) == changed


@pytest.mark.parametrize("assignment", ["task.terminations.unknown=1", "task.rewards.missing.weight=2",
                                        "algo.full_width=not-json", "task.fall_penalty=NaN",
                                        'task.rewards.right_arm.func="os.system"'])
def test_invalid_config_overrides(assignment):
    from tiangong_rehearsal.tracking.runners.config import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--method", "sm", "--out", "x", "--preset", "body_v3", "--set", assignment])

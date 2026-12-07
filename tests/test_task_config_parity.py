from pathlib import Path

import pytest
import torch

from fixtures.make_reward_golden import GOLDEN, actor_gradient, cpu_env, transition
from tiangong_rehearsal.tracking.config.load import legacy_task_cfg, load_run_config
from tiangong_rehearsal.tracking.config.presets import TASKS
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask

CASES = torch.load(GOLDEN, map_location="cpu", weights_only=True)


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


@pytest.mark.parametrize("name", TASKS)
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

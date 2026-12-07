import pytest
import torch

from fixtures.make_reward_golden import GOLDEN, actor_gradient, cpu_env, transition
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
    assert task.critic_offset == case["critic_offset"]
    for sample, expected in case["samples"]:
        actual = transition(task, sample)
        assert torch.equal(actual["fall"], expected["fall"])
        close(actual["reward"], expected["reward"])
        close(actual["alive"], expected["alive"])
        assert list(actual["terms"]) == list(expected["terms"])
        for key, value in expected["terms"].items():
            close(actual["terms"][key], value)
    if "actor_gradient" in case:
        close(actor_gradient(task, case["samples"][0][0]), case["actor_gradient"])

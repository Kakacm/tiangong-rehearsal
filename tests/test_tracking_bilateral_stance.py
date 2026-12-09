from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from tiangong_rehearsal.tracking.config.presets import BodyV4, BodyV5
from tiangong_rehearsal.tracking.env import foot_ground_impulse
from tiangong_rehearsal.tracking.mdp.rewards import bilateral_stance
from tiangong_rehearsal.tracking.runners.evaluation_metrics import support_summary
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics, support_geometry


def test_fk_center_of_mass_and_stance_mirror():
    fk = Kinematics(dtype=torch.float64)
    model = fk.model
    data = mujoco.MjData(model)
    data.qpos[fk.qids[15:22]] += np.linspace(-0.15, 0.15, 7)
    mujoco.mj_forward(model, data)
    p, rotation = fk.tensor(data.xpos), fk.tensor(data.xmat.reshape(-1, 3, 3))
    com = fk.center_of_mass(p, rotation)
    np.testing.assert_allclose(com.numpy(), data.subtree_com[fk.pelvis], atol=1e-10)
    sole = fk.soles(p[fk.body_indices], rotation[fk.body_indices])
    current = support_geometry(com, sole)
    swapped = support_geometry(com, sole.flip((-3,)))
    torch.testing.assert_close(swapped[:2], current[:2].flip((0,)))
    torch.testing.assert_close(swapped[2], 1 - current[2])


def test_standing_cost_and_gradient_only_for_reference_double_support():
    frame = torch.tensor([1, 2, 3, 4, 5, 6])
    target = torch.tensor([[0., 0., 0.53]]).repeat(7, 1)
    target[5, 0] = 0.08
    bp = torch.zeros(7, 14, 3)
    bp[6, 3, 0] = 0.05
    now = target[frame].clone()
    now[:, 2] += torch.tensor([0., -.40, .40, 0., .40, .40])
    now[3, 1] = 0.06
    q = torch.zeros(len(frame), 43)
    ctx = SimpleNamespace(ref={"support": target, "bp": bp}, next_frame=frame,
                          split=SimpleNamespace(joint_pos=q), target_joints=q.clone(),
                          now={"support": now.requires_grad_()}, task=SimpleNamespace(env=SimpleNamespace(meta={"floor_z": 0.})))
    assert "bilateral_stance" not in BodyV4().rewards
    score = bilateral_stance(ctx, **BodyV5().rewards["bilateral_stance"].params)
    assert score[0] == score[4] == score[5] == 0
    assert score[1].item() == pytest.approx(score[2].item())
    assert score[1] < 0 and score[3] < 0
    q[0, 3] = q[5, 9] = 0.3
    assert bilateral_stance(ctx, **BodyV5().rewards["bilateral_stance"].params)[0] < 0
    assert bilateral_stance(ctx, **BodyV5().rewards["bilateral_stance"].params)[5] == 0
    ctx.target_joints[0, 3] = 0.3
    assert bilateral_stance(ctx, **BodyV5().rewards["bilateral_stance"].params)[0] == 0
    score.sum().backward()
    assert torch.isfinite(now.grad).all()
    assert now.grad[1, 2] > 0 > now.grad[2, 2] and now.grad[3, 1] < 0


def test_measured_floor_impulse_and_unloaded_foot_in_both_directions():
    tags = torch.tensor([[1, 2], [2, 1], [3, 1], [1, 3], [2, 3], [0, 1], [1, 3]])
    world = torch.tensor([0, 0, 0, 1, 1, 0, 2])
    values = torch.tensor([4., 6., 10., 20., 500., 500., 0.])
    out = foot_ground_impulse(tags, world, values, 3).numpy()
    np.testing.assert_equal(out, [[10, 10], [0, 20], [0, 0]])
    series = np.vstack([out, [[20., 0.], [0., 30.]]])
    summary = support_summary(series, np.array([1, 1, 1, 1, 0], dtype=bool), 20.)
    assert summary["mean_left_share"] == summary["mean_right_share"] == 0.5
    assert summary["weak_foot_below_10pct_fraction"] == pytest.approx(2 / 3)
    assert summary["low_total_load_fraction"] == 0.25

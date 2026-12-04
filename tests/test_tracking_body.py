import json
import math
from types import SimpleNamespace

import pytest
import torch

from tiangong_rehearsal.tracking.asset import ASSET
from tiangong_rehearsal.tracking.models.sonic import BodySonic, policy_from_config
from tiangong_rehearsal.tracking.runners.config import parse_args
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics
from tiangong_rehearsal.tracking.tasks.state import DT, proprio, state
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask as Task


@pytest.fixture(scope="module")
def env():
    fk = Kinematics()
    m = fk.model
    bounds = fk.tensor([m.jnt_range[m.joint(n).id] for n in fk.drives])
    meta = json.loads((ASSET / "asset.json").read_bytes())
    return SimpleNamespace(device="cpu", drives=fk.drives, meta=meta, lo=bounds[:, 0], hi=bounds[:, 1],
                           rb_names=[m.body(i).name for i in range(1, m.nbody)])


def reference(batch=3):
    return dict(q=torch.randn(batch, 10, 43), qd=torch.randn(batch, 10, 43),
                root_R=torch.eye(3).expand(batch, 10, 3, 3), human=torch.randn(batch, 23))


def test_token_ignores_neck_hands_and_human_observations():
    torch.manual_seed(5)
    policy = BodySonic(small=True)
    assert (policy.action_dim, policy.proprio_dim, policy.token_dim, policy.encoders) == (29, 93, 64, ("robot",))
    ref, history = reference(), torch.randn(3, 10, 93)
    with torch.no_grad():
        action, hand, _ = policy.commands(ref, torch.eye(3).expand(3, 3, 3), history, torch.ones(3, dtype=bool))
        other = dict(ref, q=ref["q"].clone(), qd=ref["qd"].clone(), human=ref["human"] + 9)
        other["q"][..., 29:] += 1
        other["qd"][..., 29:] -= 1
        same, _, _ = policy.commands(other, torch.eye(3).expand(3, 3, 3), history, torch.zeros(3, dtype=bool))
    assert action.shape == (3, 29) and hand is None
    torch.testing.assert_close(action, same)


@pytest.mark.parametrize("quantized", [False, True])
def test_reconstruction_trains_encoder_and_follows_predicted_pelvis(quantized):
    torch.manual_seed(6)
    policy = BodySonic(quantized, small=True)
    ref = reference()
    rotation = torch.linalg.matrix_exp(torch.tensor([[0.0, -0.4, 0.0], [0.4, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    rotation = rotation.expand(3, 3, 3).clone().requires_grad_()
    action, _, losses = policy.commands(ref, rotation, torch.zeros(3, 10, 93), None, auxiliary=True, per_sample=True)
    assert set(losses) == set(policy.aux_weights) == {"recon"} and losses["recon"].shape == (3,)
    encoder = policy.robot.module[0].weight
    gr, ge = torch.autograd.grad(losses["recon"].sum(), (rotation, encoder), retain_graph=True)
    assert gr.abs().sum() > 0 and ge.abs().sum() > 0
    assert torch.autograd.grad(action.sum(), rotation)[0].abs().sum() > 0


def test_neck_and_hands_follow_reference_without_gradient(env):
    task = Task(env, "body")
    legacy = Task(env, "legacy")
    assert task.action_dim == 29 and task.needs_reference and task.limit_axes == list(range(29))
    a = torch.zeros(2, 29, requires_grad=True)
    target = (env.lo + env.hi) / 2 + 0.3 * (env.hi - env.lo) * torch.rand(2, 43)
    target.requires_grad_()
    offset = torch.zeros(2, 43)
    offset[:, :29] = 0.01
    offset[:, 29:] = 5.0
    command = task.command(a, offset, target)
    body = (legacy.neutral[:29] + 0.01).clamp(env.lo[:29], env.hi[:29])
    torch.testing.assert_close(command[:, :29], body.expand(2, -1))
    torch.testing.assert_close(command[:, 29:], target[:, 29:].detach())
    ga, gt = torch.autograd.grad(command.sum(), (a, target), allow_unused=True)
    assert ga.abs().sum() > 0 and gt is None
    with pytest.raises(ValueError):
        task.command(a, 0.0)
    q = torch.randn(2, 43)
    p = torch.randn(2, 3)
    observation = proprio(state(p, torch.eye(3).expand(2, 3, 3), p, p, q, q), a, task.neutral)
    assert observation.shape == (2, 93)


def test_rewards_skip_fingers_and_neck(env):
    task = Task(env, "body", body_position_weight=1.0, fall_penalty=1.0)
    assert task.reward_max == 10.0
    q = task.neutral[None].clone()
    p = torch.tensor([[0.0, 0.0, 1.0]])
    R = torch.eye(3)[None]
    s = state(p, R, p * 0, p * 0, q, q * 0)
    g = task.imagined_geom(s)
    arr = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in g.items()}
    arr.update(root_p=p.repeat(2, 1), root_R=R.repeat(2, 1, 1), q=q.repeat(2, 1))
    a = torch.zeros(1, 29)

    def terms():
        bank = SimpleNamespace(arr=arr)
        return task.reward(s, g, g, bank, torch.tensor([0]), a, a, True, p[:, :2])[-1]

    out = terms()
    assert not {"fingers_camera", "fingers_wrist", "hand_joints", "fingers"} & out.keys()
    positive = sum(v.item() for k, v in out.items() if v.item() > 0) / DT
    assert positive == pytest.approx(task.reward_max, abs=1e-4)
    arr["q"][1, 29:] += 0.5
    assert terms()["upper_joints"].item() / DT == pytest.approx(1.0)
    arr["q"][1, 12] += 0.3
    assert terms()["upper_joints"].item() / DT == pytest.approx(math.exp(-1), rel=1e-5)


def test_body_preset_builds_body_policy():
    args = parse_args(["--method", "sm", "--out", "run", "--preset", "body_v1"])
    assert (args.action_mode, args.full_width, args.fall_penalty, args.body_position_weight) == ("body", True, 1, 1)
    assert args.pelvis_drift == "pseudo_huber100" and args.fsq
    policy = policy_from_config(vars(args) | {"full_width": False})
    assert isinstance(policy, BodySonic) and policy.quantized
    assert not parse_args(["--method", "sm", "--out", "run", "--preset", "body_v1", "--no-fsq"]).fsq
    assert not parse_args(["--method", "sm", "--out", "run", "--preset", "passthrough_v1"]).fsq

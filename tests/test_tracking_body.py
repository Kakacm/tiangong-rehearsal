import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tiangong_rehearsal.tracking.asset import ASSET
from tiangong_rehearsal.tracking.config.presets import BodyV2, BodyV3
from tiangong_rehearsal.tracking.models.sonic import BodySonic, policy_from_config
from tiangong_rehearsal.tracking.runners.config import parse_args
from tiangong_rehearsal.tracking.runners.training import TrackingRunner
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics
from tiangong_rehearsal.tracking.tasks.state import DT, proprio, reset_offset, rot, split, state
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
    assert (args.task.action.mode, args.algo.full_width, args.task.fall_penalty) == ("body", True, 1)
    assert sum(args.task.rewards[k].weight for k in ("stance_body_position", "arm_body_position")) == 1
    assert args.task.rewards["pelvis_xy"].params == dict(form="pseudo_huber", scale=0.10) and args.algo.fsq
    policy = policy_from_config(replace(args, algo=replace(args.algo, full_width=False)))
    assert isinstance(policy, BodySonic) and policy.quantized
    assert not parse_args(["--method", "sm", "--out", "run", "--preset", "body_v1", "--no-fsq"]).algo.fsq
    assert not parse_args(["--method", "sm", "--out", "run", "--preset", "passthrough_v1"]).algo.fsq


def standing_pose(task, offset=(0.0, 0.0), velocity=(0.0, 0.0, 0.0)):
    q = task.neutral[None].clone()
    p = torch.tensor([[offset[0], offset[1], 1.0]])
    s = state(p, torch.eye(3)[None], torch.tensor([velocity]), p * 0, q, q * 0)
    return s, task.imagined_geom(s)


def test_v2_terms_score_still_feet_planar_speed_and_drift(env):
    task = Task(env, "body", body_position_weight=1.0, fall_penalty=1.0, pelvis_drift="exp150", reward_profile="v2")
    assert task.reward_max == 11.0 and task.critic_offset
    s, g = standing_pose(task)
    arr = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in g.items()}
    arr.update(root_p=s[:, :3].repeat(2, 1), root_R=torch.eye(3).repeat(2, 1, 1), q=split(s).joint_pos.repeat(2, 1))
    bank = SimpleNamespace(arr=arr)
    a = torch.zeros(1, 29)
    origin = torch.zeros(1, 2)

    def score(state_, now, prev=g):
        return task.reward(state_, now, prev, bank, torch.tensor([0]), a, a, True, origin)

    reward, fall, alive, parts = score(s, g)
    positive = sum(v.item() for v in parts.values() if v.item() > 0) / DT
    assert positive == pytest.approx(task.reward_max, abs=1e-4) and not fall.item()
    for key in ("root_planar_velocity", "upper_joints_coarse", "wrist_position_coarse", "feet_planted"):
        assert key in parts
    moving, _ = standing_pose(task, velocity=(0.1, 0.0, 0.3))
    assert score(moving, g)[-1]["root_planar_velocity"].item() / DT == pytest.approx(math.exp(-1), rel=1e-5)
    stepped = dict(g, bp=g["bp"].clone())
    stepped["bp"][:, 3, 0] -= 0.002  # left ankle moved 2 mm in the previous step, i.e. 0.1 m/s
    planted = score(s, g, stepped)[-1]["feet_planted"].item() / DT
    assert planted == pytest.approx(0.25 * math.expm1(-1), rel=1e-5)
    near, g_near = standing_pose(task, offset=(0.3, 0.0))
    _, fall_near, _, parts_near = score(near, g_near)
    assert not fall_near.item()
    assert parts_near["pelvis_xy"].item() / DT == pytest.approx(math.expm1(-4), rel=1e-5)
    far, g_far = standing_pose(task, offset=(0.0, 0.6))
    _, fall_far, alive_far, parts_far = score(far, g_far)
    assert fall_far.item() and alive_far.item() < 0.01 and parts_far["fall_event"].item() == -1.0


def test_v3_scores_each_limb_fingertips_and_arm_torso_clearance(env):
    task = Task(env, "body", body_position_weight=1.0, fall_penalty=1.0, pelvis_drift="exp150", reward_profile="v3")
    assert task.reward_max == 13.0 and task.critic_offset
    with pytest.raises(ValueError, match="29 body joints"):
        Task(env, "passthrough", reward_profile="v3")
    s, g = standing_pose(task)
    arr = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in g.items()}
    arr.update(root_p=s[:, :3].repeat(2, 1), root_R=torch.eye(3).repeat(2, 1, 1), q=split(s).joint_pos.repeat(2, 1))
    bank = SimpleNamespace(arr=arr)
    a = torch.zeros(1, 29)

    def score(now=g):
        return task.reward(s, now, g, bank, torch.tensor([0]), a, a, True, torch.zeros(1, 2))[-1]

    parts = score()
    assert "upper_joints" not in parts
    positive = sum(v.item() for v in parts.values() if v.item() > 0) / DT
    assert positive == pytest.approx(task.reward_max, abs=1e-4)
    arr["q"][1, 22:29] += 0.1  # right arm only
    parts = score()
    assert parts["right_arm"].item() / DT == pytest.approx(0.2 * math.exp(-1), rel=1e-5)
    assert parts["left_arm"].item() / DT == pytest.approx(0.2) and parts["right_leg"].item() / DT == pytest.approx(0.25)
    arr["q"][1, 22:29] -= 0.1
    arr["q"][1, 6:12] += 0.3  # right leg only
    parts = score()
    assert parts["right_leg_coarse"].item() / DT == pytest.approx(0.125, rel=1e-5)
    assert parts["left_leg_coarse"].item() / DT == pytest.approx(0.25)
    arr["q"][1, 6:12] -= 0.3
    arr["tips"] = arr["tips"].clone()
    arr["tips"][1, 1] += torch.tensor([0.15, 0.0, 0.0])  # right hand, both fingertips 150 mm off
    assert score()["fingertips_camera_coarse"].item() / DT == pytest.approx(0.375, rel=1e-5)
    resting = dict(g, clearance=torch.tensor([-0.003]))
    assert score(resting)["self_collision"].item() / DT == pytest.approx(-0.64, rel=1e-5)
    assert score(dict(g, clearance=torch.tensor([0.02])))["self_collision"].item() == 0


def test_critic_sees_clamped_reset_offset_in_heading_frame():
    facing_y = rot.so3_exp(torch.tensor([[0.0, 0.0, math.pi / 2]]))
    s = state(torch.zeros(1, 3), facing_y, torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, 43), torch.zeros(1, 43))
    torch.testing.assert_close(reset_offset(s, torch.tensor([[2.0, 0.0]])), torch.tensor([[0.0, -0.5]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(reset_offset(s, torch.tensor([[0.0, 0.2]])), torch.tensor([[0.2, 0.0]]), atol=1e-6, rtol=0)
    origin = torch.zeros(1, 2, requires_grad=True)
    assert torch.isfinite(torch.autograd.grad(reset_offset(s, origin).sum(), origin)[0]).all()


def test_body_v2_preset_and_actor_rate_schedule():
    args = parse_args(["--method", "sm", "--out", "run", "--preset", "body_v2", "--iterations", "20000"])
    assert isinstance(args.task, BodyV2) and args.task.rewards["pelvis_xy"].params == dict(form="exp", scale=0.15)
    assert (args.algo.lr_decay_start, args.eval.long_eval_steps) == (10000, 1500)
    runner = object.__new__(TrackingRunner)
    runner.config = args
    assert runner._lr_factor(10000) == 1.0
    assert runner._lr_factor(15000) == pytest.approx(0.55)
    assert runner._lr_factor(20000) == pytest.approx(0.1)
    runner.config = parse_args(["--method", "sm", "--out", "run", "--preset", "body_v1"])
    assert runner._lr_factor(29999) == 1.0
    v3 = parse_args(["--method", "sm", "--out", "run", "--preset", "body_v3"])
    assert isinstance(v3.task, BodyV3) and v3.task != args.task
    assert replace(v3, task=args.task, task_preset=args.task_preset, algo=replace(v3.algo, iterations=20000)) == args

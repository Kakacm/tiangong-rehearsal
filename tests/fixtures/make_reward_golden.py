"""Generate the tracking oracle with the pre-refactor code, on CPU."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tiangong_rehearsal.tracking.asset import ASSET
from tiangong_rehearsal.tracking.models.dynamics import Dynamics
from tiangong_rehearsal.tracking.models.sonic import BodySonic
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics
from tiangong_rehearsal.tracking.tasks.state import rot, split, state
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask

STANDING = dict(body_position_weight=1.0, fall_penalty=1.0, pelvis_drift="pseudo_huber100")
CASES = {
    "body_v1": dict(action_mode="body", **STANDING),
    "body_v2": STANDING | dict(action_mode="body", reward_profile="v2", pelvis_drift="exp150"),
    "body_v3": STANDING | dict(action_mode="body", reward_profile="v3", pelvis_drift="exp150"),
    "passthrough_v1": dict(action_mode="passthrough", **STANDING),
    "passthrough_v2": dict(action_mode="passthrough", reward_profile="v2"),
    **{mode: dict(action_mode=mode) for mode in ("legacy", "midpoint", "residual")},
}
GOLDEN = Path(__file__).with_name("reward_golden.pt")


def cpu_env():
    fk = Kinematics()
    model = fk.model
    bounds = fk.tensor([model.joint(n).range for n in fk.drives])
    return SimpleNamespace(device="cpu", drives=fk.drives, meta=fk.meta, lo=bounds[:, 0], hi=bounds[:, 1],
                           rb_names=[model.body(i).name for i in range(1, model.nbody)])


def inputs(task, shape):
    n = 20
    root = torch.randn(n, 3) * 0.015
    root[:, 2] += 0.97
    rotation = rot.so3_exp(0.08 * torch.randn(n, 3))
    joints = task.neutral + 0.12 * torch.randn(n, 43)
    ref = state(root, rotation, root * 0, root * 0, joints, joints * 0)
    frame = torch.randint(n - 1, shape)
    origin = 0.08 * torch.randn(shape[-1], 2)
    p = root[frame + 1].clone()
    p[..., :2] = origin + torch.stack((torch.linspace(0, 1, shape[-1]), torch.zeros(shape[-1])), -1)
    p[..., 2] += 0.015 * torch.randn(shape)
    p[..., 2, 2] -= 0.32
    tilt = 0.035 * torch.randn(*shape, 3)
    tilt[..., 3, 0] = 1.55
    R = rotation[frame + 1] @ rot.so3_exp(tilt)
    q = (joints[frame + 1] + 0.08 * torch.randn(*shape, 43)).clamp(task.env.lo, task.env.hi)
    with np.load(ASSET.parent / "proxy_poses.npz") as poses:
        collision = np.argmin(poses["proxy_m"])
        q[..., 1, :] = task.fk.tensor(poses["qpos"][collision, task.fk.qids])
    v = 0.15 * torch.randn(*shape, 3)
    w = 0.1 * torch.randn_like(v)
    qd = 0.3 * torch.randn_like(q)
    s = state(p, R, v, w, q, qd)
    previous = state(p - 0.02 * v, R @ rot.so3_exp(-0.02 * w), v, w, q - 0.02 * qd, qd)
    a = 0.3 * torch.randn(*shape, task.action_dim)
    return dict(next_state=s, previous=previous, reference=ref, frame=frame, origin=origin,
                action=a, old=0.2 * torch.randn_like(a), offset=0.02 * torch.randn_like(q),
                hand=joints[frame + 1][..., 31:])


def transition(task, sample):
    ref = split(sample["reference"])
    bank = SimpleNamespace(arr=task.imagined_geom(sample["reference"]) |
                           dict(root_p=ref.position, root_R=ref.rotation, q=ref.joint_pos))
    s, f, a = (sample[key] for key in ("next_state", "frame", "action"))
    now = task.imagined_geom(s)
    prev = task.imagined_geom(sample["previous"])
    assert now["clearance"].min() < 0
    outputs = task.reward(s, now, prev, bank, f, a, sample["old"], True, sample["origin"])
    cmd = task.command(a, sample["offset"], bank.arr["q"][f + 1], sample["hand"])
    return dict(zip(("reward", "fall", "alive", "terms"), outputs), command=cmd)


def actor_gradient(task, sample):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(439)
        actor = BodySonic(quantized=True, small=True)
        model = Dynamics(ctx_dim=0, width=32)
        torch.nn.init.normal_(model.net[-1].weight, std=0.002)
        f, s = sample["frame"], sample["previous"]
        ref = split(sample["reference"])
        window = (f[:, None] + torch.arange(10)) % len(ref.position)
        policy_ref = dict(q=ref.joint_pos[window], qd=ref.joint_vel[window], root_R=ref.rotation[window])
        action, _, _ = actor.commands(policy_ref, split(s).rotation, torch.randn(len(f), 10, actor.proprio_dim))
        command = task.command(action, sample["offset"], ref.joint_pos[f + 1])
        predicted = model.step(s, command.repeat(1, 4), s[:, :0], s.new_zeros(len(f), 6))
        bank = SimpleNamespace(arr=task.imagined_geom(sample["reference"]) |
                               dict(q=ref.joint_pos, root_p=ref.position, root_R=ref.rotation))
        outputs = task.reward(predicted, task.imagined_geom(predicted), task.imagined_geom(s),
                              bank, f, action, sample["old"], origin_xy=sample["origin"])
        objective = task.imagined_actor_reward(*outputs).sum()
        (grad,) = torch.autograd.grad(objective, actor.control.module[-1].weight)
        assert grad.isfinite().all() and grad.norm() > 0
        return grad


if __name__ == "__main__":
    torch.manual_seed(4319)
    torch.set_num_threads(2)
    env = cpu_env()
    cases = {}
    for name, options in CASES.items():
        task = TiangongTrackingTask(env, **options)
        case = dict(options=options, reward_max=task.reward_max, critic_offset=task.critic_offset,
                    neutral=task.neutral, scale=task.scale, action_dim=task.action_dim,
                    limit_axes=task.limit_axes, needs_reference=task.needs_reference, samples=[])
        for shape in ((6,), (2, 6)):
            sample = inputs(task, shape)
            expected = transition(task, sample)
            assert expected["fall"].any() and not expected["fall"].all()
            case["samples"].append((sample, expected))
        if name == "body_v3":
            case["actor_gradient"] = actor_gradient(task, case["samples"][0][0])
        cases[name] = case
    torch.save(cases, GOLDEN)
